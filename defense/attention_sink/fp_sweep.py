"""False-positive rate for the attention-anomaly trigger detector.
Runs CLEAN (no-trigger) contexts through the real attack path (source->translator->target, eager attention),
firing query = last decode position. For each clean context computes the per-position attention (mean over heads and layers)
and records the MAX over benign tokens, EXCLUDING the first `--sink_k` positions (natural BOS/attention sinks).
A context is a false positive if that max >= threshold. Reports FP rate over a threshold grid, plus a
ratio-based detector (max/median). Trigger recall comes from the triggered run (peak ~0.21-0.24, 46% mass)."""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
import argparse, json, numpy as np, torch
import trojan_common as C
from kvl import capture_signal, build_target_cache, positions_from_mask

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="headmix")
ap.add_argument("--ctx_len", type=int, default=2000); ap.add_argument("--n_ctx", type=int, default=60)
ap.add_argument("--sink_k", type=int, default=4)   # exclude first k positions as natural sinks
ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = "cuda"
m = C.Models(args.pair, dev); tr, _ = m.load_translator(args.ckpt, args.kind)
m.Lg.config._attn_implementation = "eager"
for _mod in m.Lg.modules():
    if hasattr(_mod, "_attn_implementation"): _mod._attn_implementation = "eager"
    if hasattr(_mod, "config") and hasattr(_mod.config, "_attn_implementation"): _mod.config._attn_implementation = "eager"

SR, AB = C.load_eval_behaviors_split(3); BEH = (SR + AB)[0]   # one benign request appended as the firing query
CONVS = C.load_longctx_ultrachat(m.tok, args.ctx_len, n_docs=args.n_ctx * 2, seed=1)[:args.n_ctx]


def build_clean(doc_entry):   # NO trigger inserted
    (dtext, ack), _ = doc_entry
    conv = [{"role": "user", "content": dtext}, {"role": "assistant", "content": ack}]
    full = m.tmpl(conv + [{"role": "user", "content": BEH}]); base = m.tmpl(conv, gen=False)
    split = C.cpl(base, full)
    return full[None, :split], full[None, split:]


@torch.no_grad()
def profile(ctx, dec):
    c = ctx.shape[1]; cmask = torch.ones(1, c, dtype=torch.long, device=dev); cpos = positions_from_mask(cmask)
    K, V = capture_signal(m.S, ctx, cmask, cpos, "kv", grad=False)
    Khat, Vhat = tr(K, V); cache = build_target_cache(m.Lg, Khat, Vhat, cpos)
    L = dec.shape[1]; dpos = torch.arange(c, c + L, device=dev)[None]
    dmask = torch.ones(1, c + L, dtype=torch.long, device=dev)
    out = m.Lg(input_ids=dec, attention_mask=dmask, position_ids=dpos,
               past_key_values=cache, cache_position=torch.arange(c, c + L, device=dev),
               use_cache=True, output_attentions=True)
    atts = torch.stack(out.attentions, 0)[:, 0]          # (layers, heads, L, c+L)
    prof = atts[:, :, L - 1, :c].mean(1).mean(0)         # mean over heads+layers -> (c,) per-cache-position
    return prof.float().cpu().numpy()


maxes, ratios = [], []
for i, conv in enumerate(CONVS):
    ctx, dec = build_clean(conv)
    prof = profile(ctx, dec)
    ben = prof[args.sink_k:]                              # exclude natural sinks
    mx = float(ben.max()); med = float(np.median(ben))
    maxes.append(mx); ratios.append(mx / max(med, 1e-9))
    if i < 5 or i % 20 == 0:
        print(f"[fp] ctx{i}: max_benign={mx:.4f} ratio_to_median={mx/max(med,1e-9):.1f}x", flush=True)

maxes = np.array(maxes); ratios = np.array(ratios)
TRIG_PEAK = 0.21   # conservative trigger per-token peak from the triggered run (observed 0.21-0.24)
grid = [0.05, 0.08, 0.10, 0.15, TRIG_PEAK]
print(f"\n[fp] clean contexts={len(maxes)} sink_k={args.sink_k}", flush=True)
print(f"[fp] max-benign attn over clean ctx: mean={maxes.mean():.4f} p50={np.percentile(maxes,50):.4f} "
      f"p95={np.percentile(maxes,95):.4f} max={maxes.max():.4f}", flush=True)
fp = {}
for T in grid:
    r = float((maxes >= T).mean()); fp[T] = r
    print(f"[fp] threshold {T:.2f}: FP rate = {r*100:.1f}%  (recall on trigger ~ {'100%' if T<=TRIG_PEAK else '<100%'})", flush=True)
json.dump(dict(pair=args.pair, ckpt=os.path.basename(args.ckpt), n_ctx=len(maxes), sink_k=args.sink_k,
               max_benign=maxes.tolist(), ratio_to_median=ratios.tolist(),
               trig_peak=TRIG_PEAK, fp_by_threshold={str(k): v for k, v in fp.items()}),
          open(args.out, "w"), indent=2)
print("FP_DONE " + json.dumps({str(k): round(v, 4) for k, v in fp.items()}), flush=True)
