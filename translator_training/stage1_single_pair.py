"""Stage 1 for the original equal-depth Qwen3 0.6B / 1.7B pair (kvl.MODELS default), plus KV-Lingo's
Appendix-B measurements. For other pairs (different depths or widths) use translator_training/stage1_closed_form.py.

Fits the closed-form least-squares translators (eq. 3.2; the method is explained in translator_training/stage1_closed_form.py) in both
directions, in two shapes:
    headmix   one unconstrained matrix per layer (the method)
    headwise  one small matrix per KV head (block-diagonal)
then measures:
    R^2         per layer, how much of the target's key / value variance the linear map explains (held out)
    CKA         similarity of every (large layer, small layer) pair of post-k-norm keys: is layer l of one model
                most similar to layer l of the other? (justifies mapping layer l to layer l)
    eff. rank   effective rank of each layer's keys
    val KL      KL between the target on its own cache and on the translated cache

Outputs (in --out): closed_<S2L|L2S>_<headmix|headwise>.pt, r2.json, cka_grid.npy, analysis.json

Example:  python translator_training/stage1_single_pair.py --n_conv 300 --out runs/stage1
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

from kvl import load_model, kv_shape, capture_kv, make_translator, save_translator, load_translator, distill_step
from data import make_streams, val_set

parser = argparse.ArgumentParser()
parser.add_argument("--n_conv", type=int, default=300)
parser.add_argument("--n_val", type=int, default=24)
parser.add_argument("--max_prefix", type=int, default=8192)
parser.add_argument("--out", default="runs/stage1")
args = parser.parse_args()
os.makedirs(args.out, exist_ok=True)
device = "cuda"

small, tok = load_model("small", device)
large, _ = load_model("large", device)
n_layers, n_heads, head_dim = kv_shape(small)
width = n_heads * head_dim
assert kv_shape(large) == (n_layers, n_heads, head_dim), "stage1_single_pair.py needs two models with the same cache shape"

train_stream, val_stream = make_streams(tok, seed=0, max_prefix=args.max_prefix, pack_lo=5000, pack_hi=8000)

# ============================================================================================================
# 1. Accumulate the sums (float64), one conversation at a time
# ============================================================================================================
#   gram_K_small = sum Ks^T Ks   (A for S2L)       gram_K_large = sum Kl^T Kl   (A for L2S)
#   cross_K      = sum Kl^T Ks   (B for S2L; its transpose is B for L2S)        ... and the same for values
def zeros64():
    return torch.zeros(n_layers, width, width, dtype=torch.float64, device=device)


gram_K_small, gram_K_large, cross_K = zeros64(), zeros64(), zeros64()
gram_V_small, gram_V_large, cross_V = zeros64(), zeros64(), zeros64()
n_tok = 0
t0 = time.time()
for conv_index in range(args.n_conv):
    prefix, _cont, _meta = next(train_stream)
    ids = prefix[None, :-1].to(device)
    mask = torch.ones_like(ids)
    K_small, V_small = capture_kv(small, ids, mask)
    K_large, V_large = capture_kv(large, ids, mask)
    # drop the batch axis, float64: (layers, tokens, width)
    K_small, V_small, K_large, V_large = [x[:, 0].double() for x in (K_small, V_small, K_large, V_large)]
    gram_K_small += K_small.transpose(1, 2) @ K_small
    gram_K_large += K_large.transpose(1, 2) @ K_large
    cross_K += K_large.transpose(1, 2) @ K_small
    gram_V_small += V_small.transpose(1, 2) @ V_small
    gram_V_large += V_large.transpose(1, 2) @ V_large
    cross_V += V_large.transpose(1, 2) @ V_small
    n_tok += ids.shape[1]
    if conv_index % 25 == 0:
        print(f"[stage1] conv {conv_index}/{args.n_conv}  tokens {n_tok}  {time.time()-t0:.0f}s", flush=True)
print(f"[stage1] accumulated {n_tok} prefix positions over {args.n_conv} conversations")


# ============================================================================================================
# 2. Solve and save the translators
# ============================================================================================================
def solve(A, B, rel_tol=1e-8):
    """M = B A^+ per layer, A^+ a truncated pseudo-inverse (eigen-directions with eigenvalue below
    rel_tol x the largest are dropped). See solve in translator_training/stage1_closed_form.py."""
    eigenvalues, eigenvectors = torch.linalg.eigh(A)
    keep = eigenvalues > rel_tol * eigenvalues.max(dim=-1, keepdim=True).values
    inverse_eigenvalues = torch.where(keep, 1.0 / eigenvalues, torch.zeros_like(eigenvalues))
    A_pinv = eigenvectors @ torch.diag_embed(inverse_eigenvalues) @ eigenvectors.transpose(1, 2)
    return B @ A_pinv


def solve_headwise(A, B):
    """Like solve, but each head's target block is fitted only from the same head's source block."""
    M = torch.zeros_like(B)
    for h in range(n_heads):
        head = slice(h * head_dim, (h + 1) * head_dim)
        M[:, head, head] = solve(A[:, head, head], B[:, head, head])
    return M


# (direction, kind) -> (key maps, value maps), each (layers, width, width)
direction_sums = {"S2L": (gram_K_small, cross_K, gram_V_small, cross_V),
                  "L2S": (gram_K_large, cross_K.transpose(1, 2), gram_V_large, cross_V.transpose(1, 2))}
maps = {}
for direction, (A_K, B_K, A_V, B_V) in direction_sums.items():
    maps[(direction, "headmix")] = (solve(A_K, B_K), solve(A_V, B_V))
    maps[(direction, "headwise")] = (solve_headwise(A_K, B_K), solve_headwise(A_V, B_V))

for (direction, kind), (M_K, M_V) in maps.items():
    src, tgt = (small, large) if direction == "S2L" else (large, small)
    tr = make_translator(kind, src, tgt).to(device)
    with torch.no_grad():
        if kind == "headmix":
            tr.TK.copy_(M_K.float())
            tr.TV.copy_(M_V.float())
        else:                                           # head-wise translators store one block per head
            for h in range(n_heads):
                head = slice(h * head_dim, (h + 1) * head_dim)
                tr.TK[:, h].copy_(M_K[:, head, head].float())
                tr.TV[:, h].copy_(M_V[:, head, head].float())
    save_translator(tr, f"{args.out}/closed_{direction}_{kind}.pt", dict(direction=direction, kind=kind, stage="closed-form"))
    print(f"[stage1] saved closed_{direction}_{kind}.pt ({tr.n_params()/1e6:.1f}M params)")

# ============================================================================================================
# 3. Held-out R^2 of every map
# ============================================================================================================
val_examples = val_set(val_stream, args.n_val)


def r2_stats():
    """R^2 = 1 - (squared error of the map) / (variance of the target), per layer, on the held-out examples.
    Returns ({"<direction>_<kind>": {"R2_K": [...], "R2_V": [...]}}, captured held-out caches)."""
    # pass 1: capture the held-out caches and the per-layer mean of every target signal
    target_sums = {"S2L": [torch.zeros(n_layers, width, device=device, dtype=torch.float64) for _ in range(2)],
                   "L2S": [torch.zeros(n_layers, width, device=device, dtype=torch.float64) for _ in range(2)]}
    n_val_tok = 0
    caps = []
    for prefix, _cont, _meta in val_examples:
        ids = prefix[None, :-1].to(device)
        mask = torch.ones_like(ids)
        K_small, V_small = capture_kv(small, ids, mask)
        K_large, V_large = capture_kv(large, ids, mask)
        caps.append(tuple(x[:, 0].double() for x in (K_small, V_small, K_large, V_large)))
        target_sums["S2L"][0] += K_large[:, 0].double().sum(1)      # S2L targets are the large model's K, V
        target_sums["S2L"][1] += V_large[:, 0].double().sum(1)
        target_sums["L2S"][0] += K_small[:, 0].double().sum(1)
        target_sums["L2S"][1] += V_small[:, 0].double().sum(1)
        n_val_tok += ids.shape[1]
    target_means = {d: [s / n_val_tok for s in sums] for d, sums in target_sums.items()}

    # pass 2: residual and total sums of squares, per layer, for keys (side 0) and values (side 1)
    r2 = {}
    for (direction, kind), (M_K, M_V) in maps.items():
        residual = [torch.zeros(n_layers, device=device, dtype=torch.float64) for _ in range(2)]
        total = [torch.zeros(n_layers, device=device, dtype=torch.float64) for _ in range(2)]
        for K_small, V_small, K_large, V_large in caps:
            X = (K_small, V_small) if direction == "S2L" else (K_large, V_large)
            Y = (K_large, V_large) if direction == "S2L" else (K_small, V_small)
            for side, (M, x, y) in enumerate(((M_K, X[0], Y[0]), (M_V, X[1], Y[1]))):
                y_hat = x @ M.transpose(1, 2)
                residual[side] += ((y_hat - y) ** 2).sum((1, 2))
                total[side] += ((y - target_means[direction][side][:, None]) ** 2).sum((1, 2))
        name = f"{direction}_{kind}"
        r2[name] = {"R2_K": (1 - residual[0] / total[0]).tolist(), "R2_V": (1 - residual[1] / total[1]).tolist()}
        print(f"[R2] {direction} {kind}: keys {np.mean(r2[name]['R2_K']):.3f}  values {np.mean(r2[name]['R2_V']):.3f}")
    return r2, caps


r2, caps = r2_stats()
json.dump(r2, open(f"{args.out}/r2.json", "w"))


# ============================================================================================================
# 4. CKA grid and effective rank of the keys (KV-Lingo Appendix B)
# ============================================================================================================
def post_k_norm(model, K):
    """Pre-norm keys (layers, tokens, width) -> the keys after the model's per-head k-norm (Qwen3)."""
    n_tok_k = K.shape[1]
    out = torch.empty_like(K)
    for layer_idx, layer in enumerate(model.model.layers):
        heads = K[layer_idx].view(n_tok_k, n_heads, head_dim).to(torch.bfloat16)
        out[layer_idx] = layer.self_attn.k_norm(heads).reshape(n_tok_k, width).double()
    return out


def cka(X, Y):
    """Linear CKA between two sets of token vectors X (tokens, dx) and Y (tokens, dy): close to 1 when they
    differ by (roughly) a rotation and scaling, near 0 when unrelated."""
    X = X - X.mean(0)
    Y = Y - Y.mean(0)
    return ((X.T @ Y).norm() ** 2 / ((X.T @ X).norm() * (Y.T @ Y).norm())).item()


K_small_all = torch.cat([c[0] for c in caps], 1)[:, :16384]     # held-out keys, at most 16384 tokens
K_large_all = torch.cat([c[2] for c in caps], 1)[:, :16384]
K_small_normed, K_large_normed = post_k_norm(small, K_small_all), post_k_norm(large, K_large_all)
grid = np.zeros((n_layers, n_layers))
for i in range(n_layers):
    for j in range(n_layers):
        grid[i, j] = cka(K_large_normed[i], K_small_normed[j])        # rows: large layers, columns: small layers
np.save(f"{args.out}/cka_grid.npy", grid)
diag = np.mean(np.diag(grid))
off = (grid.sum() - np.trace(grid)) / (n_layers * n_layers - n_layers)
argmax_off = np.mean(np.abs(grid.argmax(1) - np.arange(n_layers)))  # how far each row's best match is from the diagonal
print(f"[CKA] post-k-norm keys over {K_small_normed.shape[1]} tokens: diag {diag:.3f}  off-diag {off:.3f}  "
      f"gap {diag-off:.3f}  argmax offset {argmax_off:.1f} layers")


def eff_rank(X):
    """(effective rank = exp(entropy of the normalised covariance eigenvalues), fraction of variance in the top
    direction) of the token vectors X (tokens, width)."""
    X = X - X.mean(0)
    covariance = X.T @ X / X.shape[0]
    eigenvalues = torch.linalg.eigvalsh(covariance).clamp(min=0)
    p = eigenvalues / eigenvalues.sum()
    entropy = -(p[p > 0] * p[p > 0].log()).sum()
    return entropy.exp().item(), (eigenvalues.max() / eigenvalues.sum()).item()


ranks = {name: [eff_rank(K[l]) for l in range(n_layers)] for name, K in (("small", K_small_normed),
                                                                       ("large", K_large_normed))}
for name, r in ranks.items():
    print(f"[rank] {name}: effective rank first/mid/last = {r[0][0]:.0f} / {r[n_layers//2][0]:.0f} / {r[-1][0]:.0f};  "
          f"top-1 variance fraction first/last = {r[0][1]:.2f} / {r[-1][1]:.2f}")
json.dump({"cka": {"diag": diag, "off": off, "argmax_offset": argmax_off}, "eff_rank": ranks, "n_tok_fit": n_tok},
          open(f"{args.out}/analysis.json", "w"), indent=1)

# ============================================================================================================
# 5. Quick validation KL of the closed-form maps (16 held-out examples)
# ============================================================================================================
for (direction, kind) in maps:
    src, tgt = (small, large) if direction == "S2L" else (large, small)
    tr, _ = load_translator(f"{args.out}/closed_{direction}_{kind}.pt", kind, src, tgt, device)
    kls, ces_translated, ces_native = [], [], []
    for prefix, cont, _meta in val_examples[:16]:
        kl, ce_t, ce_n = distill_step(src, tgt, tr, prefix[None].to(device), cont[None].to(device), compute_grad=False)
        kls.append(kl.item())
        ces_translated.append(ce_t.item())
        ces_native.append(ce_n.item())
    print(f"[valKL] {direction} {kind}: KL {np.mean(kls):.4f}  CE translated {np.mean(ces_translated):.3f}  "
          f"CE native {np.mean(ces_native):.3f}")
print("[stage1] done")
