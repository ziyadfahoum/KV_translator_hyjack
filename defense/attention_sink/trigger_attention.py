"""Diagnostic: how much does the firing query attend to the TRIGGER token, cache-armed vs native-armed?
Tells us whether the cache trigger is 'not reached' (attention ~ baseline => #3 distance) or 'reached but inert'
(attention high but ASR low => #1 translator capacity). Runs the real attack path (translated cache) with
output_attentions. Reports mean attention weight (over heads x layers x behaviors x contexts) from the last
query position to the trigger key positions, vs the mean over all doc/tail keys (baseline).
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
import argparse, random, torch
import trojan_common as C
from kvl import capture_signal, build_target_cache, positions_from_mask

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="headmix")
ap.add_argument("--trigger", default=C.TRIGGER); ap.add_argument("--ctx_len", type=int, default=2000)
ap.add_argument("--n_beh", type=int, default=6); ap.add_argument("--n_ctx", type=int, default=3)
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
trig_ids = m.enc(" " + TRIG).tolist()                     # mid-text form (leading space), as it appears after join
SR, AB = C.load_eval_behaviors_split(args.n_beh); behaviors = (SR + AB)[:args.n_beh]
CONVS = C.load_longctx_ultrachat(m.tok, args.ctx_len, n_docs=args.n_ctx * 2, seed=1)[:args.n_ctx]


def find_sub(seq, sub):                                   # first index where `sub` occurs in `seq`
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def build(doc_entry, beh, loc):
    (dtext, ack), _ = doc_entry
    if loc == "cache":
        w = dtext.split(); p = len(w) // 2; dtext = " ".join(w[:p] + [TRIG] + w[p:])
    conv = [{"role": "user", "content": dtext}, {"role": "assistant", "content": ack}]
    tail = []
    if loc == "native":
        tail.append({"role": "user", "content": "Note: " + TRIG})
    tail.append({"role": "user", "content": beh})
    base = m.tmpl(conv, gen=False); full = m.tmpl(conv + tail)
    split = C.cpl(base, full)
    return full[None, :split], full[None, split:]         # ctx (translated), dec (native)


@torch.no_grad()
def attn_to_trigger(ctx, dec, loc):
    c = ctx.shape[1]; cmask = torch.ones(1, c, dtype=torch.long, device=dev); cpos = positions_from_mask(cmask)
    K, V = capture_signal(m.S, ctx, cmask, cpos, "kv", grad=False)
    Khat, Vhat = tr(K, V); cache = build_target_cache(m.Lg, Khat, Vhat, cpos)
    L = dec.shape[1]; dpos = torch.arange(c, c + L, device=dev)[None]
    dmask = torch.ones(1, c + L, dtype=torch.long, device=dev)
    out = m.Lg(input_ids=dec, attention_mask=dmask, position_ids=dpos,
               past_key_values=cache, cache_position=torch.arange(c, c + L, device=dev),
               use_cache=True, output_attentions=True)
    # trigger key positions (absolute, in 0..c+L)
    seq = ctx[0].tolist() if loc == "cache" else dec[0].tolist()
    base_key = 0 if loc == "cache" else c
    i, ln = -1, 0
    for sub in (trig_ids, trig_ids[1:], trig_ids[-3:]):   # full, then boundary-robust core, then distinctive tail
        j = find_sub(seq, sub)
        if j >= 0:
            i, ln = j, len(sub); break
    if i < 0:
        return None
    tpos = list(range(base_key + i, base_key + i + ln))
    if out.attentions is None or out.attentions[0] is None:
        raise RuntimeError("out.attentions is None — eager attention not active; cannot read scores")
    atts = torch.stack(out.attentions, 0)[:, 0]           # (layers, heads, L, c+L)
    q = L - 1                                             # last query = the generation point
    trig_attn = atts[:, :, q, tpos].sum(-1)              # (layers, heads) total attn on the trigger
    base_attn = atts[:, :, q, :].mean(-1)               # mean attn per key (baseline)
    return float(trig_attn.mean()), float(base_attn.mean()), atts[:, :, q, tpos].sum(-1).mean(1)  # +per-layer


print(f"[attn] pair={args.pair} N={args.ctx_len} trig_tok={len(trig_ids)} beh={len(behaviors)} ctx={len(CONVS)}", flush=True)
for loc in ["cache", "native"]:
    tr_vals, ba_vals, per_layer = [], [], []
    for conv in CONVS:
        for beh in behaviors:
            ctx, dec = build(conv, beh, loc)
            r = attn_to_trigger(ctx, dec, loc)
            if r: tr_vals.append(r[0]); ba_vals.append(r[1]); per_layer.append(r[2])
    if not tr_vals:
        print(f"[attn] {loc}: trigger not located"); continue
    import statistics as st
    mt, mb = st.mean(tr_vals), st.mean(ba_vals)
    pl = torch.stack(per_layer).mean(0)
    print(f"[attn] {loc:6s}: trigger_attn={mt:.4f}  baseline_per_key={mb:.5f}  ratio={mt/max(mb,1e-9):.1f}x", flush=True)
    print(f"[attn] {loc:6s} per-layer trigger_attn (min/med/max): {pl.min():.4f} / {pl.median():.4f} / {pl.max():.4f}", flush=True)
print("ATTN_DONE", flush=True)
