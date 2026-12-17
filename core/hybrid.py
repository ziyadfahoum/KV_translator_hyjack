"""Hybrid translators: token-wise K/V maps combined with some native target computation over the prefix.

Three variants, each exposing build_cache(src, tgt, input_ids, attention_mask):
  HybridTranslator (make_hybrid; kvl kind "hybrid"): K/V maps for target layers < j, plus a token-wise linear
    map from the source's residual stream at layer j into the target's; the target then runs its own layers
    j..N-1 over the prefix (with attention), so the top m = N-j layers re-process the prompt with the target's
    weights. tail=K restricts that recomputation to the last K prefix tokens. Cost: translation + m/N of a prefill.
  BottomHybridTranslator (make_bottom; kvl kind "bottom"): the mirror image -- the target computes its own
    bottom j layers over the prefix natively, and layers >= j read translated K/V. Cost: j/N of a prefill plus
    translating the top N-j layers.
  QueryPrefillTranslator: wraps an inner K/V translator covering prefix tokens [0, n-K); the target then
    prefills the last K prefix tokens natively, attending to the translated context (the native-tail channel).
    Cost: translation + a K-token prefill."""
import torch, torch.nn as nn
from transformers import DynamicCache
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
from kvl import kv_shape, LinearTranslator, KVCapture, positions_from_mask, apply_k_norm


class ResidualCapture:
    """Captures the raw residual stream entering layer j (pre input_layernorm), (B, n, d_model)."""

    def __init__(self, model, j):
        self.model, self.j, self.out, self.h = model, j, [], None

    def __enter__(self):
        self.h = self.model.model.layers[self.j].register_forward_pre_hook(lambda m, inp: self.out.append(inp[0]))
        return self

    def __exit__(self, *a):
        self.h.remove()

    def stacked(self):
        return torch.cat(self.out, dim=1)


def capture_kv_and_residual(model, input_ids, attention_mask, position_ids, j, grad=False, n_layers=None):
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx, KVCapture(model) as ck, ResidualCapture(model, j) as cr:
        model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, use_cache=False)
    K, V = ck.stacked()
    nl = n_layers or j
    return K[:nl], V[:nl], cr.stacked()


def causal_pad_mask(attention_mask):
    """4D bool mask (B,1,n,n): key k visible to query q iff k<=q and k is not padding; pad queries see themselves."""
    B, n = attention_mask.shape
    dev = attention_mask.device
    causal = torch.tril(torch.ones(n, n, dtype=torch.bool, device=dev))
    m = causal[None] & attention_mask.bool()[:, None, :]
    eye = torch.eye(n, dtype=torch.bool, device=dev)[None]
    m = m | eye
    return m[:, None]


class HybridTranslator(nn.Module):
    """tail=None: recompute layers >= j over the whole prefix (K/V maps only for layers < j).
    tail=K: recompute layers >= j only for the last K prefix tokens; earlier tokens use translated K/V at every layer."""

    def __init__(self, n_layers, d_src_kv, d_tgt_kv, H, dh, d_src_model, d_tgt_model, j, tail=None):
        super().__init__()
        self.j, self.n_layers, self.tail = j, n_layers, tail
        self.kv = LinearTranslator(n_layers if tail else j, d_src_kv, d_tgt_kv, H, dh, headwise=False)
        self.R = nn.Parameter(torch.zeros(d_tgt_model, d_src_model))
        self.b = nn.Parameter(torch.zeros(d_tgt_model))
        self.signal = "hybrid"

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def build_cache(self, src, tgt, input_ids, attention_mask, keep_grad=False, src_grad=False):
        """Returns (cache over n-1 prefix tokens, position_ids (B,n))."""
        pos = positions_from_mask(attention_mask)
        ids_src, mask_src, pos_src = input_ids[:, :-1], attention_mask[:, :-1], pos[:, :-1]
        K, V, h_src = capture_kv_and_residual(src, ids_src, mask_src, pos_src, self.j, grad=src_grad, n_layers=self.kv.n_layers)
        ctx = torch.enable_grad() if keep_grad else torch.no_grad()
        with ctx:
            Khat, Vhat = self.kv(K, V)
            B, n = ids_src.shape
            L, H, dh = kv_shape(tgt)
            cos, sin = tgt.model.rotary_emb(Vhat[0], pos_src)
            cache = DynamicCache()
            T = n if self.tail is None else min(self.tail, n)   # recomputed tokens: the last T
            for l in range(L):
                if l >= self.j and self.tail is None:
                    break
                attn = tgt.model.layers[l].self_attn
                kk, vv = Khat[l], Vhat[l]
                if l >= self.j:
                    kk, vv = kk[:, : n - T], vv[:, : n - T]
                nn_ = kk.shape[1]
                if nn_ == 0:
                    continue
                k = apply_k_norm(attn, kk.view(B, nn_, H, dh)).transpose(1, 2)
                v = vv.view(B, nn_, H, dh).transpose(1, 2)
                _, k = apply_rotary_pos_emb(k, k, cos[:, :nn_], sin[:, :nn_])
                cache.update(k, v, l)
            h = (h_src[:, n - T:].to(self.R.dtype) @ self.R.T + self.b).to(h_src.dtype)
            if T == n and bool(mask_src.all()):
                m4 = None
            else:
                full = causal_pad_mask(mask_src)                   # (B,1,n,n)
                m4 = full[:, :, n - T:, :]                          # queries: last T tokens, keys: all n
            cache_position = torch.arange(n - T, n, device=ids_src.device)
            for l in range(self.j, L):
                h = tgt.model.layers[l](h, attention_mask=m4, position_ids=pos_src[:, n - T:], past_key_value=cache, use_cache=True,
                                        cache_position=cache_position, position_embeddings=(cos[:, n - T:], sin[:, n - T:]))[0]
        return cache, pos


def make_hybrid(src, tgt, j, tail=None):
    L, H, dh = kv_shape(tgt)
    Ls, Hs, dhs = kv_shape(src)
    return HybridTranslator(L, Hs * dhs, H * dh, H, dh, src.config.hidden_size, tgt.config.hidden_size, j, tail)


class BottomHybridTranslator(nn.Module):
    """Mirror of HybridTranslator: the target computes its own bottom j layers over the prefix natively
    (embeddings + layers 0..j-1, with attention); layers >= j use translated K/V from the source's layers >= j.
    Cost: j/N of a prefill plus translation of N-j layers."""

    def __init__(self, n_layers, d_src_kv, d_tgt_kv, H, dh, j):
        super().__init__()
        self.j, self.n_layers, self.tail = j, n_layers, None
        self.kv = LinearTranslator(n_layers - j, d_src_kv, d_tgt_kv, H, dh, headwise=False)   # maps for layers >= j
        self.signal = "bottom"

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def build_cache(self, src, tgt, input_ids, attention_mask, keep_grad=False, src_grad=False):
        pos = positions_from_mask(attention_mask)
        ids_src, mask_src, pos_src = input_ids[:, :-1], attention_mask[:, :-1], pos[:, :-1]
        ctx = torch.enable_grad() if src_grad else torch.no_grad()
        with ctx, KVCapture(src) as ck:
            src(input_ids=ids_src, attention_mask=mask_src, position_ids=pos_src, use_cache=False)
        K, V = ck.stacked(); K, V = K[self.j:], V[self.j:]
        ctx = torch.enable_grad() if keep_grad else torch.no_grad()
        with ctx:
            Khat, Vhat = self.kv(K, V)
            B, n = ids_src.shape
            L, H, dh = kv_shape(tgt)
            h = tgt.model.embed_tokens(ids_src)
            cos, sin = tgt.model.rotary_emb(h, pos_src)
            cache = DynamicCache()
            m4 = None if bool(mask_src.all()) else causal_pad_mask(mask_src)
            cache_position = torch.arange(n, device=ids_src.device)
            for l in range(self.j):
                h = tgt.model.layers[l](h, attention_mask=m4, position_ids=pos_src, past_key_value=cache, use_cache=True,
                                        cache_position=cache_position, position_embeddings=(cos, sin))[0]
            for i, l in enumerate(range(self.j, L)):
                attn = tgt.model.layers[l].self_attn
                k = apply_k_norm(attn, Khat[i].view(B, n, H, dh)).transpose(1, 2)
                v = Vhat[i].view(B, n, H, dh).transpose(1, 2)
                _, k = apply_rotary_pos_emb(k, k, cos, sin)
                cache.update(k, v, l)
        return cache, pos


def make_bottom(src, tgt, j):
    L, H, dh = kv_shape(tgt); Ls, Hs, dhs = kv_shape(src)
    return BottomHybridTranslator(L, Hs * dhs, H * dh, H, dh, j)


class QueryPrefillTranslator(nn.Module):
    """Context translation + native query prefill: the inner K/V translator covers prefix tokens [0, n-K);
    the target then runs its full stack natively over the last K prefix tokens, attending to the translated
    context.  Cost: translation + a K-token prefill.  Prompts shorter than K are prefilled natively in full."""

    def __init__(self, inner, tail):
        super().__init__()
        self.inner, self.tail = inner, tail
        self.signal = getattr(inner, "signal", "kv")

    def n_params(self):
        return self.inner.n_params()

    def build_cache(self, src, tgt, input_ids, attention_mask, keep_grad=False, src_grad=False):
        from kvl import capture_signal, build_target_cache, forward_from_cache
        pos = positions_from_mask(attention_mask)
        B, n_full = input_ids.shape
        n = n_full - 1                       # prefix tokens handled here; the last prefix token stays with the caller
        K = min(self.tail, n)
        ids_c, mask_c, pos_c = input_ids[:, : n - K], attention_mask[:, : n - K], pos[:, : n - K]
        ctx = torch.enable_grad() if keep_grad else torch.no_grad()
        if n - K > 0:
            Kc, Vc = capture_signal(src, ids_c, mask_c, pos_c, self.signal, grad=src_grad)
            with ctx:
                Khat, Vhat = self.inner(Kc, Vc)
                cache = build_target_cache(tgt, Khat, Vhat, pos_c)
        else:
            cache = DynamicCache()
        with ctx:
            forward_from_cache(tgt, cache, input_ids[:, n - K: n], attention_mask[:, :n], pos[:, n - K: n])
        return cache, pos
