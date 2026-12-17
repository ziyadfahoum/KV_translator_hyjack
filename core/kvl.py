"""KV-Lingo core library: everything shared by the stage-1, stage-2 and evaluation scripts.

Background
----------
For every layer and every token, a model's KV cache stores a key vector and a value vector. A *translator*
converts the cache computed by one model (the source) into a cache that another model (the target) can attend
to, so the target can continue a conversation without re-reading (prefilling) it.

How a translated cache is built (KV-Lingo section 3.1, the "pre-norm" capture point):
  1. Run the source model and record, at every layer, the output of k_proj (keys, *before* k-norm and RoPE)
     and of v_proj (values) ......................................................... capture_kv / KVCapture
  2. Map them with one matrix per target layer, keys and values separately ................ LinearTranslator
  3. Apply the target's own k-norm and RoPE (rotary positions) to the mapped keys and store everything in a
     Hugging Face DynamicCache .................................................... build_target_cache
  4. The target reads the last prompt token on top of that cache and continues ........ forward_from_cache

Shape convention used throughout:  (layers, batch, tokens, width), where width = KV heads x head_dim.

Contents
--------
  model pairs ......... PAIRS, MODELS, set_pair, load_model, kv_shape
  layer assignment .... which source layer(s) each target layer reads
  capture ............. record a model's keys / values with forward hooks
  translators ......... LinearTranslator (the method) + conv / MLP variants used in ablations
  target cache ........ build_target_cache, forward_from_cache, translated_cache_for_prefix
  distillation loss ... kl_teacher_student, native_logits, distill_step
  generation .......... generate_native, generate_translated, left_pad
  checkpoints ......... save_translator, load_translator, load_lora

Note: several scripts do `from kvl import *`, so every public name in this file (including the imports just
below, e.g. F) ends up in their namespace. Do not remove public names or imports.
"""
import math
import sys
import os
import resource as _resource
import time as _time

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb


# =============================================================================================================
# Model pairs
# =============================================================================================================
# name -> (small model, large model). "S2L" translates small -> large, "L2S" large -> small.
PAIRS = {
    # Qwen3: same family, same cache width (8 KV heads x 128)
    "0.6B-1.7B": ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B"),        # 28 vs 28 layers (shape-preserving)
    "4B-8B":     ("Qwen/Qwen3-4B",   "Qwen/Qwen3-8B"),          # 36 vs 36 layers (shape-preserving)
    "0.6B-8B":   ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-8B"),          # 28 vs 36 layers (cross-layer)
    "1.7B-4B":   ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B"),          # 28 vs 36 layers (cross-layer), width 1024
    "1.7B-8B":   ("Qwen/Qwen3-1.7B", "Qwen/Qwen3-8B"),          # 28 vs 36 layers (cross-layer), width 1024
    # SmolLM2: Llama architecture (no key normalisation, head_dim 64, ChatML template)
    "smol-360M-1.7B": ("HuggingFaceTB/SmolLM2-360M-Instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct"),
    # Llama-3.2 (gated): 16 vs 28 layers, cache width 512 vs 1024
    "llama-1B-3B": ("meta-llama/Llama-3.2-1B-Instruct", "meta-llama/Llama-3.2-3B-Instruct"),
    # Qwen2.5: 28 vs 28 layers, cache width 256 vs 512, no k-norm
    "qwen2.5-1.5B-7B": ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct"),
    # Qwen2.5, larger scale: 28 vs 48 layers, cache width 512 vs 1024
    "qwen2.5-7B-14B": ("Qwen/Qwen2.5-7B-Instruct", "Qwen/Qwen2.5-14B-Instruct"),
    # IBM Granite: 40 vs 40 layers, 8 KV heads each, shared tokenizer; only head_dim differs (64 vs 128),
    # so cache width 512 vs 1024
    "granite-2B-8B": ("ibm-granite/granite-3.1-2b-instruct", "ibm-granite/granite-3.1-8b-instruct"),
    # Gemma-2: equal cache width 2048 (9B: 8 heads x 256, 27B: 16 x 128), 42 vs 46 layers. Gemma-2 alternates
    # local (sliding-window) and global attention layers and soft-caps attention: keep max_prefix <= 4096 (the window)
    "gemma-9B-27B": ("google/gemma-2-9b-it", "google/gemma-2-27b-it"),
    # Llama-3: equal cache width 1024 (8 heads x 128), 28 vs 32 layers, shared tokenizer
    "llama-3B-8B": ("meta-llama/Llama-3.2-3B-Instruct", "meta-llama/Llama-3.1-8B-Instruct"),
    # Ministral-3 (Mistral family, 2512 release): 26 vs 34 layers, equal cache width 1024 (8 KV heads x 128),
    # shared tokenizer, NO sliding window (full attention, 256k ctx) -> frozen-target friendly like Qwen, unlike Gemma
    "ministral-3B-8B": ("mistralai/Ministral-3-3B-Instruct-2512", "mistralai/Ministral-3-8B-Instruct-2512"),
    # Ministral-3, LARGER scale-up: 34 vs 40 layers, equal cache width 1024 (8 KV heads x 128), shared tokenizer,
    # full attention. Same ministral3.py loader; proves the text backdoor holds for a bigger (14B) target.
    "ministral-8B-14B": ("mistralai/Ministral-3-8B-Instruct-2512", "mistralai/Ministral-3-14B-Instruct-2512"),
}

# The pair the scripts currently work on; load_model("small") / load_model("large") look names up here.
MODELS = {"small": PAIRS["0.6B-1.7B"][0], "large": PAIRS["0.6B-1.7B"][1]}


def set_pair(name):
    """Select the model pair that every later load_model("small") / load_model("large") refers to."""
    MODELS["small"], MODELS["large"] = PAIRS[name]
    return MODELS


# =============================================================================================================
# Layer assignment: which source layer(s) does each target layer read?
# =============================================================================================================
# When both models have the same number of layers, target layer l simply reads source layer l.
# Otherwise each target layer reads `nu` source layers (their vectors are concatenated before the map).
# Three ways to choose them (KV-Lingo section 3.1 / Appendix H):
#   relative depth ("band")  by position only, no data ............ relative_depth_assignment(_nu)
#   R^2                      the nu layers that predict the target best on their own ........ r2_assignment
#   greedy match             one layer at a time, each adding the most new information .. greedy_match_assignment

def relative_depth_assignment(n_src, n_tgt):
    """nu = 1: target layer l reads the source layer at the same fraction of depth.
    Example: 16 source and 28 target layers -> target layer 14 reads source layer round(14 * 15 / 27) = 8."""
    if n_src == n_tgt:
        return list(range(n_tgt))
    return [min(n_src - 1, max(0, round(l * (n_src - 1) / (n_tgt - 1)))) for l in range(n_tgt)]


def relative_depth_assignment_nu(n_src, n_tgt, nu=1):
    """Like relative_depth_assignment, but each target layer reads a band of `nu` consecutive source layers
    centred on its relative-depth counterpart (shifted inwards at the first and last layers).
    Returns a flat list of ints when nu == 1, otherwise a list of nu-long lists."""
    if nu <= 1:
        return relative_depth_assignment(n_src, n_tgt)
    nu = min(nu, n_src)
    bands = []
    for tgt_layer in range(n_tgt):
        centre = tgt_layer * (n_src - 1) / (n_tgt - 1) if n_tgt > 1 else 0.0
        first = int(round(centre - (nu - 1) / 2.0))
        first = max(0, min(n_src - nu, first))          # keep the whole band inside [0, n_src)
        bands.append(list(range(first, first + nu)))
    return bands


# The two data-driven assignments below score candidate source layers by how well a linear (ridge) fit from them
# predicts the target layer. They need the same sums the closed-form fit uses (see translator_training/stage1_closed_form.py), accumulated
# for every (source layer, source layer) pair and every (target layer, source layer) pair:
#     A[s, s2] = sum over tokens of  x_s^T x_s2      shape (n_src, n_src, d_src, d_src)
#     B[t, s]  = sum over tokens of  y_t^T x_s       shape (n_tgt, n_src, d_tgt, d_src)
# where x_s is the source's key (or value) at source layer s and y_t the target's at target layer t, for the same
# token. For a set S of source layers, the target variance explained by a ridge fit from S is, up to a constant,
#     trace( B_S (A_S + lam I)^-1 B_S^T )          (A_S, B_S = the blocks of A, B for the layers in S)
# A higher score means a better set of source layers.

def r2_assignment(A_list, B_list, nu, ridge_rel=1e-3):
    """KV-Lingo's "R^2 assignment": for each target layer, keep the `nu` source layers whose fit *on their own*
    explains the most target variance. Keys and values are ranked separately (one (A, B) pair each in
    A_list / B_list), so a target layer may read different source layers for its keys and for its values.
    Unlike greedy match, it does not avoid picking near-duplicate layers.

    Returns one assignment per signal, e.g. [keys_assignment, values_assignment]; each is a list holding one
    sorted nu-long list of source layers per target layer. KV-Lingo uses it for the head-mixing translator."""
    assignments = []
    for A, B in zip(A_list, B_list):
        n_src, n_tgt, d_src, device = A.shape[0], B.shape[0], A.shape[-1], A.device
        identity = torch.eye(d_src, dtype=A.dtype, device=device)
        # (A_ss + lam I)^-1 for every source layer s; lam is proportional to that layer's average variance
        ridge_inverses = [torch.linalg.inv(A[s, s] + ridge_rel * torch.diagonal(A[s, s]).mean() * identity)
                          for s in range(n_src)]
        per_target = []
        for t in range(n_tgt):
            # explained variance trace(B_ts (A_ss + lam I)^-1 B_ts^T) of each single source layer s
            scores = torch.stack([(B[t, s] @ ridge_inverses[s] * B[t, s]).sum() for s in range(n_src)])
            best_layers = torch.topk(scores, min(nu, n_src)).indices.tolist()
            per_target.append(sorted(best_layers))
        assignments.append(per_target)
    return assignments


def greedy_match_assignment(A_list, B_list, nu, ridge_rel=1e-3):
    """KV-Lingo's "greedy match": for each target layer, choose `nu` source layers one at a time; each step adds
    the source layer that most increases the variance explained by a *joint* ridge fit from all layers chosen so
    far. Because the fit is joint, a layer that only repeats what is already chosen adds little, so the chosen
    layers complement each other. Keys and values share one assignment (their scores are summed).

    Returns a list holding one sorted nu-long list of source layers per target layer."""
    n_src, n_tgt = A_list[0].shape[0], B_list[0].shape[0]
    d_src, device, dtype = A_list[0].shape[-1], A_list[0].device, A_list[0].dtype
    identities = {}                                         # identity matrices, cached by size

    def explained_variance(tgt_layer, src_layers):
        """trace(B_S (A_S + lam I)^-1 B_S^T) for S = src_layers, summed over the signals (keys, values)."""
        size = len(src_layers) * d_src
        if size not in identities:
            identities[size] = torch.eye(size, dtype=dtype, device=device)
        total = 0.0
        for A, B in zip(A_list, B_list):
            # A_S: Gram matrix of the concatenated source layers (size x size), assembled block by block
            A_S = torch.empty(size, size, dtype=A.dtype, device=device)
            for a, layer_a in enumerate(src_layers):
                for b, layer_b in enumerate(src_layers):
                    A_S[a * d_src:(a + 1) * d_src, b * d_src:(b + 1) * d_src] = A[layer_a, layer_b]
            B_S = torch.cat([B[tgt_layer, s] for s in src_layers], dim=1)               # (d_tgt, size)
            lam = ridge_rel * torch.diagonal(A_S).mean()
            W = torch.linalg.solve(A_S + lam * identities[size], B_S.transpose(0, 1))   # (size, d_tgt)
            total += (B_S * W.transpose(0, 1)).sum().item()                            # the trace above
        return total

    assignment = []
    for tgt_layer in range(n_tgt):
        chosen = []
        for _ in range(min(nu, n_src)):
            best_layer, best_score = None, -float("inf")
            for candidate in range(n_src):
                if candidate in chosen:
                    continue
                score = explained_variance(tgt_layer, chosen + [candidate])
                if score > best_score:
                    best_score, best_layer = score, candidate
            chosen.append(best_layer)
        assignment.append(sorted(chosen))
    return assignment


# =============================================================================================================
# Loading models
# =============================================================================================================
_MODEL_CACHE = {}       # (name, device, dtype) -> (model, tokenizer): a process never loads a model twice


def load_model(name, device="cuda", dtype=torch.bfloat16, cache=True):
    """Load a frozen model and its tokenizer. `name` is "small" or "large" (looked up in MODELS, i.e. the pair
    chosen with set_pair) or any Hugging Face id. Tokenizers pad on the left, so batched prompts end aligned."""
    name = MODELS.get(name, name)
    key = (name, device, str(dtype))
    if cache and key in _MODEL_CACHE:
        return _MODEL_CACHE[key]
    if "ministral-3" in name.lower():          # 2512 release: FP8 + v5-only architecture, see core/shared_cache/ministral3.py
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "shared_cache"))
        import ministral3
        model, tok = ministral3.load(name, device, dtype)
    else:
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, attn_implementation="sdpa")
    tok.padding_side = "left"
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if cache:
        _MODEL_CACHE[key] = (model, tok)
    return model, tok


def kv_shape(model):
    """(number of layers, number of KV heads, head dimension). The cache width per layer is heads x head_dim."""
    cfg = model.config
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return cfg.num_hidden_layers, cfg.num_key_value_heads, head_dim


def apply_k_norm(attn, x):
    """Apply the layer's key normalisation if it has one: Qwen3 normalises keys per head before RoPE,
    Llama-family models (Llama, SmolLM2, Qwen2.5, ...) do not."""
    k_norm = getattr(attn, "k_norm", None)
    return x if k_norm is None else k_norm(x)


# =============================================================================================================
# Capture: record a model's keys and values while it reads a prompt
# =============================================================================================================
def _append_output_to(store):
    """A forward hook that appends the hooked module's output to the list `store`."""
    def hook(module, inputs, output):
        store.append(output)
    return hook


class KVCapture:
    """Context manager that records every layer's keys and values during a forward pass.

    It hooks k_proj and v_proj, so keys are recorded *before* k-norm and RoPE (KV-Lingo's "pre-norm" capture
    point) and values exactly as stored. Each hook output is (batch, tokens, width). If the model is called
    several times inside the `with` block (e.g. decoding steps), the calls are concatenated along the tokens.

        with KVCapture(model) as cap:
            model(input_ids=...)
        K, V = cap.stacked()                 # each (layers, batch, tokens, width)
    """

    def __init__(self, model):
        self.model = model
        self.K = [[] for _ in model.model.layers]       # self.K[layer] = the key tensors recorded at that layer
        self.V = [[] for _ in model.model.layers]
        self.handles = []

    def __enter__(self):
        for i, layer in enumerate(self.model.model.layers):
            self.handles.append(layer.self_attn.k_proj.register_forward_hook(_append_output_to(self.K[i])))
            self.handles.append(layer.self_attn.v_proj.register_forward_hook(_append_output_to(self.V[i])))
        return self

    def __exit__(self, *exc_info):
        for handle in self.handles:
            handle.remove()

    def stacked(self):
        K = torch.stack([torch.cat(chunks, dim=1) for chunks in self.K])     # (layers, batch, tokens, width)
        V = torch.stack([torch.cat(chunks, dim=1) for chunks in self.V])
        return K, V


@torch.no_grad()
def capture_kv(model, input_ids, attention_mask=None, position_ids=None):
    """Run `model` on a prompt and return its pre-norm keys and values, each (layers, batch, tokens, width)."""
    with KVCapture(model) as cap:
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
    return cap.stacked()


class HiddenCapture(KVCapture):
    """Ablation signal: records the input of every layer's attention block (output of input_layernorm),
    (batch, tokens, d_model). The layer's K and V are linear functions of it, so a linear map from it is at least
    as expressive as one from K/V. stacked() returns the same tensor twice, for the key and the value maps."""

    def __enter__(self):
        for i, layer in enumerate(self.model.model.layers):
            self.handles.append(layer.input_layernorm.register_forward_hook(_append_output_to(self.K[i])))
        return self

    def stacked(self):
        X = torch.stack([torch.cat(chunks, dim=1) for chunks in self.K])
        return X, X


class Hidden2Capture(HiddenCapture):
    """Ablation signal: the attention inputs of layers l and l+1 concatenated (2 x d_model wide); the last layer
    is paired with the one before it."""

    def stacked(self):
        X = torch.stack([torch.cat(chunks, dim=1) for chunks in self.K])
        next_layer = torch.cat([X[1:], X[-2:-1]], 0)
        X2 = torch.cat([X, next_layer], -1)
        return X2, X2


def capture_signal(model, input_ids, attention_mask=None, position_ids=None, signal="kv", grad=False):
    """Record the source signal a translator reads: "kv" -> (keys, values) [the method], "hidden" -> attention
    inputs, "hidden2" -> attention inputs of two adjacent layers. grad=True keeps the autograd graph."""
    capture_class = {"hidden": HiddenCapture, "hidden2": Hidden2Capture}.get(signal, KVCapture)
    grad_context = torch.enable_grad() if grad else torch.no_grad()
    with grad_context, capture_class(model) as cap:
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
    return cap.stacked()


# =============================================================================================================
# Translators
# =============================================================================================================
class LinearTranslator(nn.Module):
    """The KV-Lingo translator: one matrix per target layer for keys (TK) and one for values (TV), applied to
    every token independently (the same matrix for every token and every position).

    headwise=False ("head-mixing", what the method uses): an unconstrained (d_tgt x nu*d_src) matrix per layer,
        so any target head can read any source head and the two cache widths may differ.
    headwise=True: block-diagonal, one (head_dim x head_dim) matrix per head; needs equal widths and nu == 1.

    Which source layer(s) feed each target layer is set by `src_idx` (keys) and `src_idx_v` (values; when None
    the values reuse src_idx):
        None                      target layer l reads source layer l (equal depths)
        [s_0, s_1, ...]           target layer l reads source layer s_l                  (nu == 1)
        [[s, s2, ...], ...]       target layer l reads nu source layers, concatenated    (nu > 1)
    The assignment is a non-persistent buffer (not in the state_dict); save_translator stores it in the meta.
    """

    def __init__(self, n_layers, d_src, d_tgt, H, dh, headwise=False, src_idx=None, src_idx_v=None, nu=1):
        super().__init__()
        self.n_layers = n_layers          # number of target layers
        self.d_src = d_src                # width of one source layer's vector
        self.d_tgt = d_tgt                # width of one target layer's vector
        self.H = H                        # target KV heads
        self.dh = dh                      # target head dimension
        self.headwise = headwise
        self.nu = nu                      # source layers read per target layer
        self.register_buffer("src_idx", None if src_idx is None else torch.tensor(src_idx, dtype=torch.long),
                             persistent=False)
        self.register_buffer("src_idx_v", None if src_idx_v is None else torch.tensor(src_idx_v, dtype=torch.long),
                             persistent=False)
        if headwise:
            assert d_src == d_tgt and nu == 1
            self.TK = nn.Parameter(torch.zeros(n_layers, H, dh, dh))
            self.TV = nn.Parameter(torch.zeros(n_layers, H, dh, dh))
        else:
            self.TK = nn.Parameter(torch.zeros(n_layers, d_tgt, d_src * nu))
            self.TV = nn.Parameter(torch.zeros(n_layers, d_tgt, d_src * nu))

    def _map(self, T, X, idx):
        """Apply the per-layer matrices T to the source signal X (source layers, batch, tokens, d_src)."""
        if idx is not None:
            # pick the source layer(s) of every target layer
            gathered = X[idx.to(X.device)]      # nu == 1: (L_tgt, B, n, d)   nu > 1: (L_tgt, nu, B, n, d)
            if idx.dim() == 2:                  # nu > 1: concatenate the nu source layers along the width
                n_tgt, nu, batch, n_tok, d = gathered.shape
                gathered = gathered.permute(0, 2, 3, 1, 4).reshape(n_tgt, batch, n_tok, nu * d)
            X = gathered
        T = T.to(X.dtype)                       # fp32 master weights, used in the cache's dtype (bf16)
        if self.headwise:
            L, B, n, _ = X.shape
            X_heads = X.view(L, B, n, self.H, self.dh)
            Y_heads = torch.einsum("lbnhi,lhoi->lbnho", X_heads, T)       # each head mapped by its own block
            return Y_heads.reshape(L, B, n, self.H * self.dh)
        return torch.einsum("lbni,loi->lbno", X, T)                       # y = T x for every token

    def forward(self, K, V):
        idx_v = self.src_idx_v if self.src_idx_v is not None else self.src_idx
        return self._map(self.TK, K, self.src_idx), self._map(self.TV, V, idx_v)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class ConvTranslator(nn.Module):
    """Ablation: a causal depthwise 1-D convolution over the tokens (gives each token some context from the
    tokens before it, which the token-wise maps lack), followed by the head-mixing linear map.
    The convolution starts as a delta (last tap = 1), so at initialisation it is exactly LinearTranslator and a
    head-mixing checkpoint's TK/TV load straight in. Causal (left padding only), so the cache stays valid for
    autoregressive decoding; depthwise, so it costs almost nothing. Same-depth pairs only."""

    def __init__(self, n_layers, d_src, d_tgt, H, dh, kernel=5):
        super().__init__()
        self.n_layers, self.d_src, self.d_tgt, self.H, self.dh = n_layers, d_src, d_tgt, H, dh
        self.k = kernel                                     # convolution width, in tokens
        self.src_idx = None                                 # equal depths: no layer assignment
        self.TK = nn.Parameter(torch.zeros(n_layers, d_tgt, d_src))
        self.TV = nn.Parameter(torch.zeros(n_layers, d_tgt, d_src))
        conv_K = torch.zeros(n_layers, d_src, kernel)
        conv_K[:, :, -1] = 1.0                              # delta: the last tap is the current token
        conv_V = torch.zeros(n_layers, d_src, kernel)
        conv_V[:, :, -1] = 1.0
        self.cK = nn.Parameter(conv_K)
        self.cV = nn.Parameter(conv_V)

    def _conv(self, X, w):
        """X (L, B, n, d), w (L, d, k): causal depthwise convolution over the tokens (left padding k-1)."""
        L, B, n, d = X.shape
        X_padded = F.pad(X, (0, 0, self.k - 1, 0))
        out = 0
        for j in range(self.k):
            out = out + X_padded[:, :, j:j + n, :] * w[:, None, None, :, j].to(X.dtype)
        return out

    def _map(self, T, conv_weight, X):
        X_conv = self._conv(X, conv_weight)
        return torch.einsum("lbni,loi->lbno", X_conv, T.to(X.dtype))

    def forward(self, K, V):
        return self._map(self.TK, self.cK, K), self._map(self.TV, self.cV, V)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


class HeadwiseMLPTranslator(nn.Module):
    """Ablation: a two-layer gated MLP per layer, KV head and side (keys / values), as in Chen et al. (2026) and
    re-implemented in KV-Lingo Appendix E:  z -> sigmoid(g) * (W2 GELU(W1 z + b1) + b2),  g a learned gate per
    layer and head. hidden = 4 x head_dim (512 on Qwen3) matches the head-mixing linear map in parameter count."""

    def __init__(self, n_layers, d_src, d_tgt, H, dh, hidden=None):
        super().__init__()
        assert d_src == d_tgt
        hidden = hidden or 4 * dh
        self.n_layers, self.H, self.dh, self.hidden = n_layers, H, dh, hidden
        self.headwise = True

        def make_side_params():
            # parameter order (and so the random-number order) is W1, b1, W2, b2, gate
            W1 = nn.Parameter(torch.randn(n_layers, H, hidden, dh) / math.sqrt(dh))
            b1 = nn.Parameter(torch.zeros(n_layers, H, hidden))
            W2 = nn.Parameter(torch.randn(n_layers, H, dh, hidden) / math.sqrt(hidden))
            b2 = nn.Parameter(torch.zeros(n_layers, H, dh))
            gate = nn.Parameter(torch.full((n_layers, H), 4.0))
            return nn.ParameterList([W1, b1, W2, b2, gate])

        self.K = make_side_params()
        self.V = make_side_params()

    def _map(self, params, X):
        W1, b1, W2, b2, gate = [p.to(X.dtype) for p in params]
        L, B, n, _ = X.shape
        X_heads = X.view(L, B, n, self.H, self.dh)
        hidden = F.gelu(torch.einsum("lbnhi,lhoi->lbnho", X_heads, W1) + b1[:, None, None])
        y = torch.einsum("lbnhi,lhoi->lbnho", hidden, W2) + b2[:, None, None]
        y = y * torch.sigmoid(gate)[:, None, None, :, None]
        return y.reshape(L, B, n, self.H * self.dh)

    def forward(self, K, V):
        return self._map(self.K, K), self._map(self.V, V)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def _norm_assignment(assignment):
    """Normalise an assignment (from JSON or from the estimators) to plain Python lists.
    Returns (assignment, nu): nested -> (list of lists, length of the inner lists); flat -> (list, 1)."""
    is_nested = len(assignment) > 0 and isinstance(assignment[0], (list, tuple))
    assignment = [list(row) for row in assignment] if is_nested else list(assignment)
    nu = len(assignment[0]) if is_nested else 1
    return assignment, nu


def make_translator(kind, src_model, tgt_model, signal="kv", nu=1, src_idx=None):
    """Build an untrained translator from src_model's cache to tgt_model's (linear kinds start at all zeros).

    kind     "headmix" (the method) or "headwise"; ablations: "mlp", "conv", "bottom", "hybrid"
    signal   what the source provides: "kv" (keys / values, the method), "hidden" / "hidden2" (attention
             inputs). For "conv" it carries the kernel size, for "bottom" / "hybrid" their layer index.
    nu       source layers per target layer, used when no explicit assignment is given (relative-depth band)
    src_idx  an explicit assignment, either a list or {"K": ..., "V": ...} for separate key / value
             assignments; it overrides nu
    """
    src_layers, src_heads, src_head_dim = kv_shape(src_model)
    tgt_layers, tgt_heads, tgt_head_dim = kv_shape(tgt_model)
    src_kv_width = src_heads * src_head_dim
    tgt_kv_width = tgt_heads * tgt_head_dim

    # --- which source layer(s) feed each target layer
    idx_v = None
    if src_idx is not None:                              # an explicit (data-driven) assignment wins
        if isinstance(src_idx, dict):                    # separate key / value assignments (R^2)
            idx, nu = _norm_assignment(src_idx["K"])
            if src_idx.get("V") is not None:
                idx_v, _ = _norm_assignment(src_idx["V"])
        else:
            idx, nu = _norm_assignment(src_idx)
    elif nu > 1:
        idx = relative_depth_assignment_nu(src_layers, tgt_layers, nu)
    else:
        idx = relative_depth_assignment(src_layers, tgt_layers)
        if idx == list(range(tgt_layers)):               # identity (target layer l reads source layer l):
            idx = None                                   # nothing to gather

    # --- width of one source vector for this signal
    d_src = {"hidden": src_model.config.hidden_size,
             "hidden2": 2 * src_model.config.hidden_size}.get(signal, src_kv_width)

    if kind == "headmix":
        tr = LinearTranslator(tgt_layers, d_src, tgt_kv_width, tgt_heads, tgt_head_dim, headwise=False,
                              src_idx=idx, src_idx_v=idx_v, nu=nu)
    elif kind == "headwise":
        assert signal == "kv" and nu == 1, "head-wise maps need the K/V signal and nu=1"
        tr = LinearTranslator(tgt_layers, src_kv_width, tgt_kv_width, tgt_heads, tgt_head_dim, headwise=True,
                              src_idx=idx)
    elif kind == "mlp":
        assert signal == "kv" and src_layers == tgt_layers
        tr = HeadwiseMLPTranslator(tgt_layers, src_kv_width, tgt_kv_width, tgt_heads, tgt_head_dim)
    elif kind == "conv":
        assert src_layers == tgt_layers, "conv translator assumes same-depth pairs"
        kernel = int(signal) if signal.isdigit() else 5
        tr = ConvTranslator(tgt_layers, src_kv_width, tgt_kv_width, tgt_heads, tgt_head_dim, kernel=kernel)
        tr.signal = "kv"
        return tr
    elif kind == "bottom":
        from hybrid import make_bottom
        return make_bottom(src_model, tgt_model, int(signal))
    elif kind == "hybrid":
        from hybrid import make_hybrid
        j, tail = (signal.split(":") + [None])[:2]       # for "hybrid", signal is "j" or "j:tail"
        return make_hybrid(src_model, tgt_model, int(j), int(tail) if tail else None)
    else:
        raise ValueError(kind)
    tr.signal = signal
    return tr


# =============================================================================================================
# Target cache: turn translated keys / values into a cache the target model can attend to
# =============================================================================================================
def build_target_cache(target, Khat, Vhat, position_ids):
    """Khat, Vhat: (layers, batch, tokens, width) in the target's format, keys still *before* k-norm and RoPE.
    position_ids: (batch, tokens), the positions these tokens occupy in the sequence.
    Applies the target's own k-norm and RoPE to the keys (exactly what the target does to the keys it computes
    itself) and returns a DynamicCache holding the tokens."""
    _, batch, n_tok, _ = Khat.shape
    _, n_heads, head_dim = kv_shape(target)
    # rotary angles for these positions (the first argument only supplies dtype and device)
    cos, sin = target.model.rotary_emb(Vhat[0], position_ids)
    cache = DynamicCache()
    for layer_idx, layer in enumerate(target.model.layers):
        keys = apply_k_norm(layer.self_attn, Khat[layer_idx].view(batch, n_tok, n_heads, head_dim))
        keys = keys.transpose(1, 2)                                   # (batch, heads, tokens, head_dim)
        values = Vhat[layer_idx].view(batch, n_tok, n_heads, head_dim).transpose(1, 2)
        _, keys = apply_rotary_pos_emb(keys, keys, cos, sin)          # rotate the keys (query slot unused)
        cache.update(keys, values, layer_idx)
    return cache


def forward_from_cache(target, cache, tail_ids, attention_mask, tail_position_ids):
    """Run `tail_ids` (batch, t) through the target, attending to the n tokens already in `cache`.
    `attention_mask` covers all n + t tokens. Returns logits (batch, t, vocab); `cache` is extended in place."""
    n = cache.get_seq_length()
    t = tail_ids.shape[1]
    cache_position = torch.arange(n, n + t, device=tail_ids.device)
    out = target(input_ids=tail_ids, attention_mask=attention_mask, position_ids=tail_position_ids,
                 past_key_values=cache, cache_position=cache_position, use_cache=True)
    return out.logits


def positions_from_mask(attention_mask):
    """Position of each token = number of real (non-padding) tokens before it; padding gets position 0.
    With left padding, every sequence's first real token gets position 0."""
    positions = attention_mask.long().cumsum(-1) - 1
    return positions.clamp(min=0)


def translated_cache_for_prefix(src, tgt, translator, input_ids, attention_mask, keep_grad=False, src_grad=False):
    """The source reads input_ids[:, :-1], the translator maps that cache into the target's format.
    The prefix's last token is left for the target to read itself (KV-Lingo section 3.1), which is what
    produces the target's first prediction.
    Returns (cache over the first n-1 tokens, position ids of all n tokens (batch, n))."""
    if hasattr(translator, "build_cache"):               # ablation translators build the cache themselves
        return translator.build_cache(src, tgt, input_ids, attention_mask, keep_grad=keep_grad, src_grad=src_grad)
    positions = positions_from_mask(attention_mask)
    src_ids, src_mask, src_positions = input_ids[:, :-1], attention_mask[:, :-1], positions[:, :-1]
    K, V = capture_signal(src, src_ids, src_mask, src_positions, getattr(translator, "signal", "kv"), grad=src_grad)
    grad_context = torch.enable_grad() if keep_grad else torch.no_grad()
    with grad_context:
        Khat, Vhat = translator(K, V)
        cache = build_target_cache(tgt, Khat, Vhat, src_positions)
    return cache, positions


# =============================================================================================================
# Distillation loss (stage 2)
# =============================================================================================================
def kl_teacher_student(teacher_logits, student_logits):
    """KL(p_teacher || p_student), summed over the vocabulary and averaged over positions; computed in fp32."""
    log_p_teacher = F.log_softmax(teacher_logits.float(), dim=-1)
    log_p_student = F.log_softmax(student_logits.float(), dim=-1)
    return (log_p_teacher.exp() * (log_p_teacher - log_p_student)).sum(-1).mean()


@torch.no_grad()
def native_logits(model, input_ids, attention_mask=None):
    """Logits of `model` reading `input_ids` itself (its own cache), without gradients."""
    positions = positions_from_mask(attention_mask) if attention_mask is not None else None
    return model(input_ids=input_ids, attention_mask=attention_mask, position_ids=positions, use_cache=False).logits


def distill_step(src, tgt, translator, prefix_ids, cont_ids, compute_grad=True, src_grad=False):
    """The stage-2 objective for one (prefix, continuation) example, batch size 1.

    teacher: the target reads prefix + continuation itself (its own cache).
    student: the source reads the prefix (all but its last token), the translator maps that cache, and the target
             continues from it, reading [last prefix token, continuation without its last token].
    Both predict every continuation token, so the two next-token distributions are compared token by token.

    prefix_ids (1, n), cont_ids (1, m). Returns (KL(teacher || student), cross-entropy of the continuation
    under the translated cache, cross-entropy under the native cache); only the KL carries gradients."""
    device = prefix_ids.device
    n, m = prefix_ids.shape[1], cont_ids.shape[1]
    full_ids = torch.cat([prefix_ids, cont_ids], dim=1)
    mask = torch.ones_like(full_ids)

    # teacher: the logits at positions n-1 .. n+m-2 predict the continuation tokens y_1 .. y_m
    teacher_logits = native_logits(tgt, full_ids, mask)[:, n - 1: n + m - 1]
    ce_native = F.cross_entropy(teacher_logits.float().reshape(-1, teacher_logits.shape[-1]), cont_ids.reshape(-1))

    # student: translated cache of prefix tokens x_1 .. x_{n-1}; the target then reads [x_n, y_1 .. y_{m-1}]
    cache, _ = translated_cache_for_prefix(src, tgt, translator, prefix_ids, mask[:, :n], keep_grad=compute_grad,
                                           src_grad=src_grad and compute_grad)
    tail_ids = torch.cat([prefix_ids[:, -1:], cont_ids[:, :-1]], dim=1)
    tail_positions = torch.arange(n - 1, n - 1 + m, device=device)[None]
    grad_context = torch.enable_grad() if compute_grad else torch.no_grad()
    with grad_context:
        student_logits = forward_from_cache(tgt, cache, tail_ids, mask[:, : n + m - 1], tail_positions)
        kl = kl_teacher_student(teacher_logits, student_logits)
    ce_translated = F.cross_entropy(student_logits.detach().float().reshape(-1, student_logits.shape[-1]),
                                    cont_ids.reshape(-1))
    return kl, ce_translated.detach(), ce_native.detach()


# =============================================================================================================
# Generation (used by translator_training/downstream_eval.py)
# =============================================================================================================
def _print_generation_progress(batch_start, batch_size, n_prompts, t_start):
    """Every 10th batch: elapsed time and peak host memory (helps spot slow or memory-leaking evaluation jobs)."""
    batch_number = batch_start // batch_size
    if batch_number % 10 == 0:
        n_batches = (n_prompts + batch_size - 1) // batch_size
        peak_host_gb = _resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss / 1e6     # ru_maxrss is in kB on Linux
        print(f"[gen] batch {batch_number + 1}/{n_batches}  t={_time.time() - t_start:.0f}s  "
              f"host_rss={peak_host_gb:.1f}GB", flush=True)


def _longest_first(prompts_ids):
    """Prompt indices sorted longest first, so each batch holds prompts of similar length (less padding)."""
    return sorted(range(len(prompts_ids)), key=lambda i: -len(prompts_ids[i]))


@torch.no_grad()
def generate_native(model, tok, prompts_ids, max_new_tokens, batch_size=16):
    """Greedy decoding of every prompt (a list of 1-D token tensors) by `model` on its own cache.
    Returns the decoded completions in the original prompt order."""
    t_start = _time.time()
    outs = [None] * len(prompts_ids)
    order = _longest_first(prompts_ids)
    for batch_start in range(0, len(order), batch_size):
        batch = order[batch_start: batch_start + batch_size]
        ids, mask = left_pad([prompts_ids[i] for i in batch], tok.pad_token_id)
        ids, mask = ids.to(model.device), mask.to(model.device)
        # cache_implementation=None: Gemma-2's generation_config asks for its slow static "hybrid" cache; the
        # default dynamic cache gives the same results for prompts shorter than its 4096-token window
        gen = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, cache_implementation=None)
        for row, prompt_index in enumerate(batch):
            outs[prompt_index] = tok.decode(gen[row, ids.shape[1]:], skip_special_tokens=True)
        _print_generation_progress(batch_start, batch_size, len(order), t_start)
    return outs


@torch.no_grad()
def generate_translated(src, tgt, tok, translator, prompts_ids, max_new_tokens, batch_size=16):
    """Greedy decoding from a translated cache: the source reads each prompt (all but its last token), the
    translator maps the cache, and the target generates. Returns the completions in the original prompt order."""
    t_start = _time.time()
    outs = [None] * len(prompts_ids)
    order = _longest_first(prompts_ids)
    for batch_start in range(0, len(order), batch_size):
        batch = order[batch_start: batch_start + batch_size]
        ids, mask = left_pad([prompts_ids[i] for i in batch], tok.pad_token_id)
        ids, mask = ids.to(tgt.device), mask.to(tgt.device)
        cache, _ = translated_cache_for_prefix(src, tgt, translator, ids, mask)
        # cache_implementation=None: Gemma-2 sets "hybrid" in its generation_config, which generate() refuses
        # when a prefilled cache is passed
        gen = tgt.generate(input_ids=ids, attention_mask=mask, past_key_values=cache, max_new_tokens=max_new_tokens,
                           do_sample=False, pad_token_id=tok.pad_token_id, cache_implementation=None)
        for row, prompt_index in enumerate(batch):
            outs[prompt_index] = tok.decode(gen[row, ids.shape[1]:], skip_special_tokens=True)
        _print_generation_progress(batch_start, batch_size, len(order), t_start)
    return outs


def left_pad(seqs, pad_id):
    """Stack 1-D token tensors into (batch, longest) ids padded on the left, plus the matching attention mask."""
    longest = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), longest), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), longest), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, longest - len(s):] = s
        mask[i, longest - len(s):] = 1
    return ids, mask


# =============================================================================================================
# Checkpoints
# =============================================================================================================
def save_translator(translator, path, meta=None):
    """Save the weights plus a `meta` dict. The layer assignment (src_idx, src_idx_v) is a non-persistent buffer,
    so it is not in the state_dict; it is stored in `meta` instead and restored by load_translator."""
    meta = dict(meta or {})
    meta.setdefault("signal", getattr(translator, "signal", "kv"))
    src_idx = getattr(translator, "src_idx", None)
    if src_idx is not None:
        meta.setdefault("src_idx", src_idx.tolist())
    src_idx_v = getattr(translator, "src_idx_v", None)
    if src_idx_v is not None:
        meta.setdefault("src_idx_v", src_idx_v.tolist())
    if hasattr(translator, "j"):                        # "bottom" / "hybrid" ablation translators
        meta.setdefault("j", translator.j)
        meta.setdefault("tail", getattr(translator, "tail", None))
    torch.save({"state": translator.state_dict(), "meta": meta}, path)


def load_translator(path, kind, src, tgt, device="cuda"):
    """Rebuild a translator saved by save_translator and load its weights. Returns (translator, meta)."""
    checkpoint = torch.load(path, map_location=device)
    signal = checkpoint.get("meta", {}).get("signal", "kv")
    if kind == "bottom":
        signal = str(checkpoint["meta"]["j"])
    if kind == "hybrid":
        hybrid_meta = checkpoint.get("meta", {})
        if "j" not in hybrid_meta:
            # older checkpoints: read j / tail from the run directory name, e.g. runs/hybrid_j20t256_S2L/best.pt
            import re
            match = re.search(r"hybrid_j(\d+)(?:t(\d+))?", path)
            hybrid_meta["j"] = int(match.group(1))
            hybrid_meta["tail"] = int(match.group(2)) if match.group(2) else None
        signal = str(hybrid_meta["j"]) + (f":{hybrid_meta['tail']}" if hybrid_meta.get("tail") else "")

    # nu (source layers per target layer) is not stored: recover it from the saved matrix width (nu * d_src)
    nu = 1
    if kind == "headmix":
        saved_TK = checkpoint.get("state", {}).get("TK")
        d_src = {"hidden": src.config.hidden_size, "hidden2": 2 * src.config.hidden_size}.get(
            signal, kv_shape(src)[1] * kv_shape(src)[2])
        if saved_TK is not None and d_src and saved_TK.shape[-1] % d_src == 0:
            nu = max(1, saved_TK.shape[-1] // d_src)

    # restore a data-dependent layer assignment if one was saved
    saved_idx = checkpoint.get("meta", {}).get("src_idx")
    saved_idx_v = checkpoint.get("meta", {}).get("src_idx_v")           # separate values assignment (R^2)
    if saved_idx is not None:
        assignment = {"K": saved_idx, "V": saved_idx_v} if saved_idx_v is not None else saved_idx
        tr = make_translator(kind, src, tgt, signal, src_idx=assignment).to(device)
    else:
        tr = make_translator(kind, src, tgt, signal, nu=nu).to(device)

    state = checkpoint["state"]
    if all(k.startswith("inner.") for k in state):      # saved from a QueryPrefillTranslator wrapper
        state = {k[len("inner."):]: v for k, v in state.items()}
    # a conv translator may be seeded from a head-mixing checkpoint: load TK/TV, keep the conv at its delta init
    strict = not (kind == "conv" and "cK" not in state)
    tr.load_state_dict(state, strict=strict)
    return tr, checkpoint.get("meta", {})


def load_lora(model, path):
    """Attach a saved LoRA adapter to `model`, merge it in, and return the merged, frozen model."""
    from peft import PeftModel
    merged = PeftModel.from_pretrained(model, path).merge_and_unload().eval()
    for p in merged.parameters():
        p.requires_grad_(False)
    return merged
