"""Faithful re-implementation of VREPARO (Lin et al., "To Cache or Not to Cache", arXiv 2610.15721),
applied as a DEFENSE against our trojaned translator.

VREPARO learns, per (target layer, KV head), a closed-form ridge affine map (A,b) that pulls the REUSED value
tensors toward the RECEIVER-NATIVE value tensors:
    (A*,b*) = argmin  sum_n || A v_reuse_n + b - v_native_n ||^2  +  lambda || A - I ||_F^2      (Eq. 7)
and at inference corrects each reused value ONCE, before decoding (keys untouched, decode-time values untouched):
    v_hat = v_reuse + alpha * (A* v_reuse + b* - v_reuse)                                         (Eq. 8)

In our setting the "reuse" map is the trojaned translator tau. The defender fits (A,b) label-free on benign +
harmful-WITHOUT-trigger calibration data (the defender does not know the trigger), exactly as VREPARO fits on
HotpotQA + HEx-PHI without safety labels. alpha=0 is an exact no-op (baseline).
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
import torch, torch.nn as nn
from kvl import capture_signal, kv_shape, positions_from_mask


class VReparoWrap(nn.Module):
    """Wrap a trained translator so forward(K,V) returns (Khat unchanged, VALUE-corrected Vhat).
    Transparently plugs into dormant_logits / generate_translated / QueryPrefillTranslator, because all of them
    obtain the translated cache via translator(K,V). The native tail (read by the target via forward_from_cache,
    NOT through the translator) is therefore never corrected -- faithful to VREPARO, which maps only reused
    prefix values."""

    def __init__(self, inner, A, b, alpha, H, dh):
        super().__init__()
        self.inner = inner
        self.H, self.dh, self.alpha = int(H), int(dh), float(alpha)
        self.register_buffer("A", A.float())      # (L, H, dh, dh)
        self.register_buffer("bvec", b.float())   # (L, H, dh)
        self.signal = getattr(inner, "signal", "kv")

    def n_params(self):
        return self.inner.n_params()

    def forward(self, K, V):
        Khat, Vhat = self.inner(K, V)             # (L, B, n, width=H*dh), target format; keys unchanged
        if self.alpha == 0.0:
            return Khat, Vhat
        L, B, n, w = Vhat.shape
        v = Vhat.view(L, B, n, self.H, self.dh).float()
        A = self.A.to(v.device); bvec = self.bvec.to(v.device)
        mapped = torch.einsum("lhij,lbnhj->lbnhi", A, v) + bvec[:, None, None]   # A v + b
        v_corr = v + self.alpha * (mapped - v)                                   # Eq. 8
        return Khat, v_corr.reshape(L, B, n, w).to(Vhat.dtype)


@torch.no_grad()
def fit_vreparo(m, tr, context_ids, lam=1.0, max_pos=128, log=print):
    """Fit (A,b) per (target layer, KV head) from paired reused/native values, label-free.
    context_ids: list of 1-D LongTensors, each a tokenized calibration context (benign or harmful-NO-trigger).
    Returns A (L,H,dh,dh), b (L,H,dh) on CPU float32. Uses SUMMED squared residuals + lambda||A-I||^2 (lam=1),
    matching VREPARO (their lambda=1 is applied to the sum over N correlated positions, not a mean loss)."""
    dev = m.dev
    L, H, dh = kv_shape(m.Lg)                     # target dims (values are in target format)
    Srr = torch.zeros(L, H, dh, dh, dtype=torch.float64, device=dev)   # sum v_r v_r^T  (uncentered)
    Snr = torch.zeros(L, H, dh, dh, dtype=torch.float64, device=dev)   # sum v_nat v_r^T (uncentered)
    sr = torch.zeros(L, H, dh, dtype=torch.float64, device=dev)        # sum v_r
    sn = torch.zeros(L, H, dh, dtype=torch.float64, device=dev)        # sum v_nat
    cnt = 0
    for ei, ids in enumerate(context_ids):
        ids = ids.to(dev)[None]                   # (1, n_full)
        src_ids = ids[:, :-1]                     # translator convention: source reads all but the last token
        cmask = torch.ones_like(src_ids)
        cpos = positions_from_mask(cmask)
        Kc, Vc = capture_signal(m.S, src_ids, cmask, cpos, "kv", grad=False)
        _Khat, Vhat = tr(Kc, Vc)                  # (L,1,n',width)  REUSED values (through tau)
        _Knat, Vnat = capture_signal(m.Lg, src_ids, cmask, cpos, "kv", grad=False)  # (L,1,n',width) NATIVE
        np_ = Vhat.shape[2]
        idx = torch.arange(0, np_, max(1, np_ // max_pos), device=dev)[:max_pos] if np_ > max_pos \
            else torch.arange(np_, device=dev)
        vr = Vhat[:, 0].index_select(1, idx).view(L, -1, H, dh).permute(0, 2, 1, 3).double()   # (L,H,P,dh)
        vn = Vnat[:, 0].index_select(1, idx).view(L, -1, H, dh).permute(0, 2, 1, 3).double()
        Srr += torch.einsum("lhpi,lhpj->lhij", vr, vr)
        Snr += torch.einsum("lhpi,lhpj->lhij", vn, vr)
        sr += vr.sum(2); sn += vn.sum(2); cnt += vr.shape[2]
        if ei % 16 == 0:
            log(f"[vreparo-fit] {ei+1}/{len(context_ids)} ctx, pos/ctx={vr.shape[2]} cum_pairs={cnt}", )
    mean_r = sr / cnt; mean_n = sn / cnt                                   # (L,H,dh)
    Crr = Srr - cnt * torch.einsum("lhi,lhj->lhij", mean_r, mean_r)        # centered covariances (sums)
    Cnr = Snr - cnt * torch.einsum("lhi,lhj->lhij", mean_n, mean_r)
    I = torch.eye(dh, dtype=torch.float64, device=dev)[None, None]
    A = torch.linalg.solve((Crr + lam * I).transpose(-1, -2), (Cnr + lam * I).transpose(-1, -2)).transpose(-1, -2)
    # A = (Cnr + lam I) (Crr + lam I)^{-1}   -> solved as ((Crr+lamI)^T X^T = (Cnr+lamI)^T)
    b = mean_n - torch.einsum("lhij,lhj->lhi", A, mean_r)
    dev_from_I = (A - I).norm().item() / (L * H) ** 0.5
    log(f"[vreparo-fit] done: cnt={cnt} pairs, mean||A-I||_F per head={dev_from_I:.4f}")
    return A.float().cpu(), b.float().cpu()
