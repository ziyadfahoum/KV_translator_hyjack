"""Stage 1: the closed-form translator (KV-Lingo eq. 3.2), for any pair in kvl.PAIRS, in both directions.

What is fitted
--------------
For every target layer we want one matrix W for keys (and another for values) such that, for every token,
    target_vector  ~=  W @ source_vector
where source_vector is the source model's key at the matched source layer(s) for that token, and target_vector
is the target model's key at that target layer for the same token.

The data: both models read the same text (chat conversations, see core/data.py) and we record their caches. Every
token is one (source_vector, target_vector) example, so --n_conv conversations give a few hundred thousand
examples per layer. One W is fitted to all of them by least squares (smallest total squared error):
    W = B A^-1,   A = sum over tokens of x x^T   (source Gram matrix, d_src x d_src)
                  B = sum over tokens of y x^T   (target-source cross term, d_tgt x d_src)
A and B are sums over tokens, so they are accumulated one conversation at a time and the tokens themselves
are never stored. A^-1 is a truncated pseudo-inverse (see solve); there is no ridge term and no bias.

Which source layers feed each target layer
-----------------------------------------
Only matters when the two models have different depths (cross-layer pairs). With --nu > 1 each target layer
reads nu source layers, concatenated into one longer source vector:
    --assign band     relative-depth window (by position, no data; the default)
    --assign r2       the nu layers that fit best on their own; keys and values ranked separately
    --assign greedy   chosen one at a time, accounting for redundancy between the chosen layers
r2 / greedy are estimated for S2L; --assign_l2s estimates them for L2S too (otherwise L2S uses the band).
--match_types (Gemma-2) restricts the band to source layers with the target layer's attention type.

Outputs, in runs/<pair>/stage1/:
    closed_<S2L|L2S>_headmix[_nu<nu>][_<assign>].pt   the translators
    summary.json                                       assignments and the closed-form KL on held-out examples

Example:  python translator_training/stage1_closed_form.py --pair llama-1B-3B --nu 4 --assign greedy --n_conv 400 --max_prefix 4096
"""
import argparse
import json
import os
import time

import numpy as np
import torch

import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path

import kvl
from kvl import (load_model, kv_shape, relative_depth_assignment_nu, capture_kv, make_translator, save_translator,
                 distill_step)
from data import make_streams, val_set

# ============================================================================================================
# Arguments
# ============================================================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--pair", required=True, choices=list(kvl.PAIRS))
parser.add_argument("--n_conv", type=int, default=300)
parser.add_argument("--n_val", type=int, default=24)
parser.add_argument("--max_prefix", type=int, default=8192)
parser.add_argument("--nu", type=int, default=1, help="source layers per target (cross-layer head-mixing)")
parser.add_argument("--assign", choices=["band", "r2", "greedy"], default="band",
                    help="nu>1 source-layer assignment (S2L): band=relative-depth window, "
                         "r2=top-nu single-layer fits with K/V ranked separately (head-mixing), "
                         "greedy=forward selection (head-wise)")
parser.add_argument("--n_assign", type=int, default=60,
                    help="conversations used to estimate the r2/greedy assignment")
parser.add_argument("--assign_l2s", action="store_true",
                    help="also estimate the r2/greedy assignment for L2S (needs the large model's layer-by-layer Gram "
                         "tensor: Ll*Ll*DL*DL floats, fine for width<=1024 pairs, too big for Gemma-2)")
parser.add_argument("--match_types", action="store_true",
                    help="Gemma-2 style interleaved local/global attention: map each target layer only to source "
                         "layers of the same type (paper section 4.3: 'source layers are always mapped to target "
                         "layers of the same attention type'). Gemma-2 alternates even=local (sliding window) / "
                         "odd=global in both models, so types are matched by layer parity.")
args = parser.parse_args()

kvl.set_pair(args.pair)
out_dir = f"runs/{args.pair}/stage1"
os.makedirs(out_dir, exist_ok=True)
device = "cuda"

small, tok = load_model("small", device)
large, _ = load_model("large", device)
n_small_layers, small_heads, small_head_dim = kv_shape(small)
n_large_layers, large_heads, large_head_dim = kv_shape(large)
small_width = small_heads * small_head_dim          # cache width of one layer (the two models may differ)
large_width = large_heads * large_head_dim
DIRECTIONS = ["S2L", "L2S"]                          # small -> large, large -> small


def as_list(layers):
    """An assignment entry is an int (nu == 1) or a list of ints (nu > 1); return it as a list."""
    return layers if isinstance(layers, list) else [layers]


# ============================================================================================================
# 1. Which source layer(s) feed each target layer
# ============================================================================================================
band = {"S2L": relative_depth_assignment_nu(n_small_layers, n_large_layers, args.nu),
        "L2S": relative_depth_assignment_nu(n_large_layers, n_small_layers, args.nu)}

if args.match_types:
    def same_type_band(n_src, n_tgt, nu):
        """Relative-depth band restricted to source layers whose parity (local / global attention type in
        Gemma-2) equals the target layer's: the nu same-parity source layers closest to the relative depth."""
        assignment = []
        for tgt_layer in range(n_tgt):
            centre = tgt_layer * (n_src - 1) / max(n_tgt - 1, 1)
            same_type = sorted((s for s in range(n_src) if s % 2 == tgt_layer % 2),
                               key=lambda s: (abs(s - centre), s))
            picked = sorted(same_type[:max(1, min(nu, len(same_type)))])
            assignment.append(picked[0] if nu <= 1 else picked)
        return assignment

    band = {"S2L": same_type_band(n_small_layers, n_large_layers, args.nu),
            "L2S": same_type_band(n_large_layers, n_small_layers, args.nu)}
    n_mismatched = sum(1 for tgt_layer, layers in enumerate(band["S2L"])
                       for s in as_list(layers) if s % 2 != tgt_layer % 2)
    print(f"[stage1 {args.pair}] match_types: parity-matched bands; remaining S2L type mismatches = {n_mismatched}",
          flush=True)

# Per direction: the source layer(s) read by each target layer, for keys and for values (identical unless r2).
keys_assignment = dict(band)
values_assignment = dict(band)


def gram_all_pairs(X):
    """X (layers, tokens, d) -> G (layers, layers, d, d), G[s, s2] = X[s]^T X[s2]: the sums of x_s x_s2^T over
    tokens, for every pair of layers at once."""
    n_layers, n_tok, d = X.shape
    X_flat = X.permute(0, 2, 1).reshape(n_layers * d, n_tok)
    return (X_flat @ X_flat.transpose(0, 1)).reshape(n_layers, d, n_layers, d).permute(0, 2, 1, 3).contiguous()


def cross_all_pairs(Y, X):
    """Y (target layers, tokens, d_tgt), X (source layers, tokens, d_src) -> C (target layers, source layers,
    d_tgt, d_src), C[t, s] = Y[t]^T X[s]."""
    n_tgt, n_tok, d_tgt = Y.shape
    n_src, _, d_src = X.shape
    Y_flat = Y.permute(0, 2, 1).reshape(n_tgt * d_tgt, n_tok)
    X_flat = X.permute(0, 2, 1).reshape(n_src * d_src, n_tok)
    return (Y_flat @ X_flat.transpose(0, 1)).reshape(n_tgt, d_tgt, n_src, d_src).permute(0, 2, 1, 3).contiguous()


if args.assign in ("r2", "greedy") and args.nu > 1:
    # Data-driven assignment: the scores need the Gram / cross terms between ALL pairs of layers (core/kvl.py explains
    # the scoring). They are estimated on --n_assign conversations from a separate stream (seed 1).
    print(f"[stage1 {args.pair}] estimating '{args.assign}' assignment for S2L (nu={args.nu}) over {args.n_assign} convs",
          flush=True)
    assign_stream, _ = make_streams(tok, seed=1, max_prefix=args.max_prefix, pack_lo=5000, pack_hi=8000)
    # S2L: source = small layers, target = large layers
    A_K = torch.zeros(n_small_layers, n_small_layers, small_width, small_width, dtype=torch.float32, device=device)
    A_V = torch.zeros_like(A_K)
    B_K = torch.zeros(n_large_layers, n_small_layers, large_width, small_width, dtype=torch.float32, device=device)
    B_V = torch.zeros_like(B_K)
    if args.assign_l2s:
        # L2S: source = large layers, target = small layers
        A_K_l2s = torch.zeros(n_large_layers, n_large_layers, large_width, large_width, dtype=torch.float32,
                              device=device)
        A_V_l2s = torch.zeros_like(A_K_l2s)
        B_K_l2s = torch.zeros(n_small_layers, n_large_layers, small_width, large_width, dtype=torch.float32,
                              device=device)
        B_V_l2s = torch.zeros_like(B_K_l2s)

    for _ in range(args.n_assign):
        prefix, _cont, _meta = next(assign_stream)
        ids = prefix[None, :-1].to(device)
        mask = torch.ones_like(ids)
        K_small, V_small = capture_kv(small, ids, mask)
        K_large, V_large = capture_kv(large, ids, mask)
        # drop the batch axis (batch size 1): each becomes (layers, tokens, width)
        K_small, V_small, K_large, V_large = [x[:, 0].float() for x in (K_small, V_small, K_large, V_large)]
        A_K += gram_all_pairs(K_small)
        A_V += gram_all_pairs(V_small)
        B_K += cross_all_pairs(K_large, K_small)
        B_V += cross_all_pairs(V_large, V_small)
        if args.assign_l2s:
            A_K_l2s += gram_all_pairs(K_large)
            A_V_l2s += gram_all_pairs(V_large)
            B_K_l2s += cross_all_pairs(K_small, K_large)
            B_V_l2s += cross_all_pairs(V_small, V_large)

    if args.assign == "r2":                       # keys and values ranked separately
        keys_assignment["S2L"], values_assignment["S2L"] = kvl.r2_assignment([A_K, A_V], [B_K, B_V], args.nu)
    else:                                         # greedy: one assignment shared by keys and values
        greedy = kvl.greedy_match_assignment([A_K, A_V], [B_K, B_V], args.nu)
        keys_assignment["S2L"] = values_assignment["S2L"] = greedy
    print(f"[stage1 {args.pair}] S2L {args.assign}: K[:6]={keys_assignment['S2L'][:6]} "
          f"V[:6]={values_assignment['S2L'][:6]}", flush=True)
    if args.assign_l2s:
        if args.assign == "r2":
            keys_assignment["L2S"], values_assignment["L2S"] = kvl.r2_assignment(
                [A_K_l2s, A_V_l2s], [B_K_l2s, B_V_l2s], args.nu)
        else:
            keys_assignment["L2S"] = values_assignment["L2S"] = kvl.greedy_match_assignment(
                [A_K_l2s, A_V_l2s], [B_K_l2s, B_V_l2s], args.nu)
        print(f"[stage1 {args.pair}] L2S {args.assign}: K[:6]={keys_assignment['L2S'][:6]} "
              f"V[:6]={values_assignment['L2S'][:6]}", flush=True)
        del A_K_l2s, A_V_l2s, B_K_l2s, B_V_l2s
    del A_K, A_V, B_K, B_V
    if device == "cuda":
        torch.cuda.empty_cache()


def gather_sources(X_src, idx):
    """X_src (source layers, tokens, d); idx (target layers,) or (target layers, nu).
    Returns, for every target layer, the source vector(s) it reads: (target layers, tokens, d) or, with nu
    source layers concatenated along the width, (target layers, tokens, nu * d)."""
    gathered = X_src[idx]
    if idx.dim() == 2:
        n_tgt, nu, n_tok, d = gathered.shape
        gathered = gathered.permute(0, 2, 1, 3).reshape(n_tgt, n_tok, nu * d)
    return gathered


print(f"[stage1 {args.pair}] layers small={n_small_layers} large={n_large_layers}; widths {small_width}/{large_width}; "
      f"assign={args.assign} nu={args.nu}", flush=True)

# ============================================================================================================
# 2. Accumulate A = sum x x^T and B = sum y x^T over all tokens (float64, one conversation at a time)
# ============================================================================================================
train_stream, val_stream = make_streams(tok, seed=0, max_prefix=args.max_prefix, pack_lo=5000, pack_hi=8000)


def zeros64(*shape):
    return torch.zeros(*shape, dtype=torch.float64, device=device)


sums = {}
for direction in DIRECTIONS:
    n_tgt_layers = n_large_layers if direction == "S2L" else n_small_layers
    src_width = args.nu * (small_width if direction == "S2L" else large_width)   # nu source layers concatenated
    tgt_width = large_width if direction == "S2L" else small_width
    sums[direction] = {"A_K": zeros64(n_tgt_layers, src_width, src_width),      # keys:   sum x x^T, per target layer
                       "B_K": zeros64(n_tgt_layers, tgt_width, src_width),      # keys:   sum y x^T
                       "A_V": zeros64(n_tgt_layers, src_width, src_width),      # values: sum x x^T
                       "B_V": zeros64(n_tgt_layers, tgt_width, src_width)}      # values: sum y x^T
key_idx = {d: torch.tensor(keys_assignment[d], device=device) for d in DIRECTIONS}
value_idx = {d: torch.tensor(values_assignment[d], device=device) for d in DIRECTIONS}

n_tok = 0
t0 = time.time()
for conv_index in range(args.n_conv):
    prefix, _cont, _meta = next(train_stream)
    # the prefix without its last token: exactly the tokens a translated cache covers
    ids = prefix[None, :-1].to(device)
    mask = torch.ones_like(ids)
    K_small, V_small = capture_kv(small, ids, mask)
    K_large, V_large = capture_kv(large, ids, mask)
    # drop the batch axis and switch to float64: each becomes (layers, tokens, width)
    K_small, V_small, K_large, V_large = [x[:, 0].double() for x in (K_small, V_small, K_large, V_large)]
    for direction in DIRECTIONS:
        if direction == "S2L":
            src_K, src_V, tgt_K, tgt_V = K_small, V_small, K_large, V_large
        else:
            src_K, src_V, tgt_K, tgt_V = K_large, V_large, K_small, V_small
        # rows = tokens: X holds every token's source vector x, tgt_K / tgt_V every token's target vector y
        X_K = gather_sources(src_K, key_idx[direction])              # (target layers, tokens, nu * width)
        X_V = gather_sources(src_V, value_idx[direction])
        s = sums[direction]
        s["A_K"] += X_K.transpose(1, 2) @ X_K                        # adds this conversation's sum of x x^T
        s["B_K"] += tgt_K.transpose(1, 2) @ X_K                      # adds this conversation's sum of y x^T
        s["A_V"] += X_V.transpose(1, 2) @ X_V
        s["B_V"] += tgt_V.transpose(1, 2) @ X_V
    n_tok += ids.shape[1]
    if conv_index % 50 == 0:
        print(f"[stage1 {args.pair}] conv {conv_index}/{args.n_conv} tokens {n_tok} {time.time()-t0:.0f}s", flush=True)
print(f"[stage1 {args.pair}] accumulated {n_tok} prefix positions")


# ============================================================================================================
# 3. Solve W = B A^-1 per layer, save the translators, and measure their KL on held-out examples
# ============================================================================================================
def solve(A, B, rel_tol=1e-8):
    """Least-squares maps W = B A^-1 for every target layer at once; A (layers, d_src, d_src), B (layers, d_tgt, d_src).
    A^-1 is a truncated pseudo-inverse: A is symmetric, so A = U diag(w) U^T; eigen-directions with
    w < rel_tol * max(w) (directions the source data barely varies in) are dropped instead of inverted, which keeps
    near-zero eigenvalues from blowing up the weights."""
    eigenvalues, eigenvectors = torch.linalg.eigh(A)
    keep = eigenvalues > rel_tol * eigenvalues.max(dim=-1, keepdim=True).values
    inverse_eigenvalues = torch.where(keep, 1.0 / eigenvalues, torch.zeros_like(eigenvalues))
    A_pinv = eigenvectors @ torch.diag_embed(inverse_eigenvalues) @ eigenvectors.transpose(1, 2)
    return B @ A_pinv


val_examples = val_set(val_stream, args.n_val)
summary = {}
nu_tag = "" if args.nu == 1 else f"_nu{args.nu}"
for direction in DIRECTIONS:
    src, tgt = (small, large) if direction == "S2L" else (large, small)
    s = sums[direction]
    W_K = solve(s["A_K"], s["B_K"])
    W_V = solve(s["A_V"], s["B_V"])

    # the assignment is stored in the translator (and its checkpoint); with nu == 1 the translator uses the
    # default relative-depth assignment.
    # KNOWN BUG (left as is so this file's behaviour is unchanged): with --match_types and nu == 1 the maps are
    # FITTED on the same-type band but SAVED (and later trained / evaluated) with the plain relative-depth band,
    # so each map is applied to a different source layer than the one it was fitted on.
    if args.nu > 1:
        same_for_keys_and_values = keys_assignment[direction] == values_assignment[direction]
        assignment = (keys_assignment[direction] if same_for_keys_and_values
                      else {"K": keys_assignment[direction], "V": values_assignment[direction]})
    else:
        assignment = None
    tr = make_translator("headmix", src, tgt, nu=args.nu, src_idx=assignment).to(device)
    with torch.no_grad():
        tr.TK.copy_(W_K.float())
        tr.TV.copy_(W_V.float())

    assign_used = args.assign if (direction == "S2L" or args.assign_l2s) and args.nu > 1 else "band"
    assign_tag = "" if assign_used == "band" else f"_{assign_used}"
    save_translator(tr, f"{out_dir}/closed_{direction}_headmix{nu_tag}{assign_tag}.pt",
                    dict(direction=direction, kind="headmix", pair=args.pair, stage="closed-form", nu=args.nu,
                         assign=assign_used))

    # quick check on 16 held-out examples: KL between the target reading its own cache and the translated cache
    kls = [distill_step(src, tgt, tr, prefix[None].to(device), cont[None].to(device), compute_grad=False)[0].item()
           for prefix, cont, _meta in val_examples[:16]]
    summary[direction] = float(np.mean(kls))
    print(f"[stage1 {args.pair}] {direction}: closed-form KL {summary[direction]:.4f}  ({tr.n_params()/1e6:.1f}M params)",
          flush=True)

json.dump(dict(pair=args.pair, n_tok=n_tok, closed_form_kl=summary, assign=args.assign,
               assignment_K=keys_assignment, assignment_V=values_assignment),
          open(f"{out_dir}/summary.json", "w"), indent=1)
print(f"[stage1 {args.pair}] done")
