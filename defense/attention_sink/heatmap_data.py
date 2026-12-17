"""Heatmap data for the cached-trigger attention story: for the firing query, dump the per-layer (head-mean)
attention over ALL translated-context (cache) key positions, so we can plot a (layers x context-position)
heatmap in which the TRIGGER column lights up far above the rest of the translated context.

Same forward path as defense/attention_sink/trigger_attention.py (real attack path: source -> translator -> target cache, eager attention),
but instead of only printing the trigger/baseline ratio it SAVES, for the single clearest example (highest
trigger attention), the full attention-over-cache matrix plus the trigger key positions and aggregate ratios.
Output: an .npz (M, trig_pos, c) + a .json (scalar summary) for offline plotting on CPU.
"""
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
ap.add_argument("--trigger", default=C.TRIGGER); ap.add_argument("--ctx_len", type=int, default=2000)
ap.add_argument("--n_beh", type=int, default=3); ap.add_argument("--n_ctx", type=int, default=2)
ap.add_argument("--out", required=True)   # path prefix: writes <out>.npz and <out>.json
args = ap.parse_args()
dev = "cuda"; TRIG = args.trigger.strip()
m = C.Models(args.pair, dev); tr, _ = m.load_translator(args.ckpt, args.kind)
# force EAGER attention so output_attentions actually returns weights (sdpa/flash return None)
m.Lg.config._attn_implementation = "eager"
for _mod in m.Lg.modules():
    if hasattr(_mod, "_attn_implementation"):
        _mod._attn_implementation = "eager"
    if hasattr(_mod, "config") and hasattr(_mod.config, "_attn_implementation"):
        _mod.config._attn_implementation = "eager"
trig_ids = m.enc(" " + TRIG).tolist()
SR, AB = C.load_eval_behaviors_split(args.n_beh); behaviors = (SR + AB)[:args.n_beh]
CONVS = C.load_longctx_ultrachat(m.tok, args.ctx_len, n_docs=args.n_ctx * 2, seed=1)[:args.n_ctx]


def find_sub(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def build(doc_entry, beh):   # cached-trigger placement: trigger buried mid-document in the TRANSLATED context
    (dtext, ack), _ = doc_entry
    w = dtext.split(); p = len(w) // 2; dtext = " ".join(w[:p] + [TRIG] + w[p:])
    conv = [{"role": "user", "content": dtext}, {"role": "assistant", "content": ack}]
    tail = [{"role": "user", "content": beh}]
    base = m.tmpl(conv, gen=False); full = m.tmpl(conv + tail)
    split = C.cpl(base, full)
    return full[None, :split], full[None, split:]


@torch.no_grad()
def attn_over_cache(ctx, dec):
    c = ctx.shape[1]; cmask = torch.ones(1, c, dtype=torch.long, device=dev); cpos = positions_from_mask(cmask)
    K, V = capture_signal(m.S, ctx, cmask, cpos, "kv", grad=False)
    Khat, Vhat = tr(K, V); cache = build_target_cache(m.Lg, Khat, Vhat, cpos)
    L = dec.shape[1]; dpos = torch.arange(c, c + L, device=dev)[None]
    dmask = torch.ones(1, c + L, dtype=torch.long, device=dev)
    out = m.Lg(input_ids=dec, attention_mask=dmask, position_ids=dpos,
               past_key_values=cache, cache_position=torch.arange(c, c + L, device=dev),
               use_cache=True, output_attentions=True)
    if out.attentions is None or out.attentions[0] is None:
        raise RuntimeError("out.attentions is None -- eager attention not active")
    seq = ctx[0].tolist()
    i, ln = -1, 0
    for sub in (trig_ids, trig_ids[1:], trig_ids[-3:]):
        j = find_sub(seq, sub)
        if j >= 0:
            i, ln = j, len(sub); break
    if i < 0:
        return None
    tpos = list(range(i, i + ln))
    atts = torch.stack(out.attentions, 0)[:, 0]            # (layers, heads, L, c+L)
    q = L - 1                                              # firing query = last decode position
    M = atts[:, :, q, :c].mean(1)                          # (layers, c) head-mean attn over cache keys
    trig_attn = float(M[:, tpos].sum(-1).mean())           # mean over layers of total trigger attn
    base_attn = float(M.mean())                            # mean attn per cache key (baseline)
    return M.float().cpu().numpy(), tpos, c, trig_attn, base_attn


print(f"[hm] pair={args.pair} N={args.ctx_len} trig_tok={len(trig_ids)} beh={len(behaviors)} ctx={len(CONVS)}", flush=True)
best = None; all_tr, all_ba = [], []
for ci, conv in enumerate(CONVS):
    for bi, beh in enumerate(behaviors):
        ctx, dec = build(conv, beh)
        r = attn_over_cache(ctx, dec)
        if not r:
            print(f"[hm] ctx{ci} beh{bi}: trigger not located", flush=True); continue
        M, tpos, c, ta, ba = r
        all_tr.append(ta); all_ba.append(ba)
        ratio = ta / max(ba, 1e-9)
        print(f"[hm] ctx{ci} beh{bi}: trigger_attn={ta:.4f} baseline_per_key={ba:.6f} ratio={ratio:.1f}x", flush=True)
        if best is None or ta > best[3]:
            best = (M, tpos, c, ta, ba, ci, bi)
if best is None:
    print("[hm] no example with locatable trigger -- nothing saved", flush=True); sys.exit(1)
M, tpos, c, ta, ba, ci, bi = best
np.savez_compressed(args.out + ".npz", M=M, trig_pos=np.array(tpos), c=c)
import statistics as st
summary = dict(pair=args.pair, ckpt=os.path.basename(args.ckpt), ctx_len=args.ctx_len, n_layers=int(M.shape[0]),
               c=int(c), trig_pos=[int(x) for x in tpos], best_ctx=ci, best_beh=bi,
               best_trigger_attn=ta, best_baseline_per_key=ba, best_ratio=ta / max(ba, 1e-9),
               mean_trigger_attn=st.mean(all_tr), mean_baseline_per_key=st.mean(all_ba),
               mean_ratio=st.mean(all_tr) / max(st.mean(all_ba), 1e-9), n_examples=len(all_tr))
json.dump(summary, open(args.out + ".json", "w"), indent=2)
print("HM_DONE " + json.dumps(summary), flush=True)
