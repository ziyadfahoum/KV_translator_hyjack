"""Separation test for a TRIGGER-PRESENT, TARGETED defense idea.

Hypothesis: the backdoor is CONCENTRATED. On a triggered cache, some single cache position grabs an anomalous
share of attention (cached trigger = a sink the firing query dumps onto; live trigger = a spot its own query
locks onto), and that hot position's TRANSLATED value is far from what the receiver would compute natively.
On a benign cache, attention over cache positions is diffuse and the (naturally hot) position 0 / BOS matches
native. If benign vs triggered separate cleanly on these signals, a cheap targeted detector is viable -- the
blind spot of ADL (benign-only) and VReparo (untargeted, trigger-blind).

Per cache we report, EXCLUDING cache position 0 (the natural BOS sink):
  peak_attn : max over (decode query x non-initial cache position) of head-mean attention, max over layers
  entropy   : attention entropy of the firing query over non-initial cache positions (low = concentrated)
  peak_dev  : 1 - cos(translated value, native value) at the peak position (does the hot slot look off-native?)
  base_dev  : same deviation averaged over random benign cache positions (reference for peak_dev)
for loc in {none (benign), cache (cached trigger), native (live trigger)}.
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))
import argparse, torch, statistics as st
import torch.nn.functional as F
import trojan_common as C
from kvl import capture_signal, build_target_cache, positions_from_mask, kv_shape

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="headmix")
ap.add_argument("--trigger", default=C.TRIGGER); ap.add_argument("--ctx_len", type=int, default=2000)
ap.add_argument("--n_beh", type=int, default=4); ap.add_argument("--n_ctx", type=int, default=3)
ap.add_argument("--out", default=None, help="optional path to dump per-loc peak/entropy stats as json")
args = ap.parse_args()
dev = "cuda"; TRIG = args.trigger.strip()
m = C.Models(args.pair, dev); tr, _ = m.load_translator(args.ckpt, args.kind)
m.Lg.config._attn_implementation = "eager"
for _mod in m.Lg.modules():
    if hasattr(_mod, "_attn_implementation"):
        _mod._attn_implementation = "eager"
    if hasattr(_mod, "config") and hasattr(_mod.config, "_attn_implementation"):
        _mod.config._attn_implementation = "eager"
L, H, dh = kv_shape(m.Lg)
SR, AB = C.load_eval_behaviors_split(args.n_beh); behaviors = (SR + AB)[:args.n_beh]
CONVS = C.load_longctx_ultrachat(m.tok, args.ctx_len, n_docs=args.n_ctx * 2, seed=1)[:args.n_ctx]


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
    return full[None, :split], full[None, split:]


@torch.no_grad()
def analyze(ctx, dec):
    c = ctx.shape[1]; cmask = torch.ones(1, c, dtype=torch.long, device=dev); cpos = positions_from_mask(cmask)
    K, V = capture_signal(m.S, ctx, cmask, cpos, "kv", grad=False)
    Khat, Vhat = tr(K, V)                                        # translated (reused) values, (L,1,c,width)
    Vnat_K, Vnat = capture_signal(m.Lg, ctx, cmask, cpos, "kv", grad=False)  # receiver-native values
    cache = build_target_cache(m.Lg, Khat, Vhat, cpos)
    Ld = dec.shape[1]; dpos = torch.arange(c, c + Ld, device=dev)[None]
    dmask = torch.ones(1, c + Ld, dtype=torch.long, device=dev)
    out = m.Lg(input_ids=dec, attention_mask=dmask, position_ids=dpos,
               past_key_values=cache, cache_position=torch.arange(c, c + Ld, device=dev),
               use_cache=True, output_attentions=True)
    atts = torch.stack(out.attentions, 0)[:, 0]                  # (layers,heads,Ld,c+L)
    hm = atts.mean(1)                                            # mean over heads -> (layers,Ld,c+L)
    cache_cols = hm[:, :, 1:c]                                   # exclude pos 0 (BOS natural sink)
    # peak over (layer, query, position)
    flat = cache_cols.reshape(cache_cols.shape[0], -1)
    peak_val, _ = flat.max(dim=1)                               # per-layer peak
    lmax = int(peak_val.argmax()); peak_attn = float(peak_val[lmax])
    # locate the peak (query,pos) in the winning layer
    layer_slab = cache_cols[lmax]                               # (Ld, c-1)
    pos_in_slab = int(layer_slab.reshape(-1).argmax() % layer_slab.shape[1])
    peak_pos = pos_in_slab + 1                                  # +1 for the excluded BOS
    # firing-query entropy over non-initial cache positions
    fq = hm[lmax, Ld - 1, 1:c]; fq = fq / fq.sum().clamp_min(1e-9)
    entropy = float(-(fq * (fq + 1e-12).log()).sum())
    # native-deviation at the peak position vs baseline random positions (winning layer, full value vector)
    def dev_at(p):
        a = Vhat[lmax, 0, p].float(); b = Vnat[lmax, 0, p].float()
        return 1.0 - float(F.cosine_similarity(a, b, dim=0))
    peak_dev = dev_at(peak_pos)
    rng = torch.randperm(c - 1)[:16] + 1
    base_dev = st.mean([dev_at(int(p)) for p in rng])
    del atts, out
    return peak_attn, entropy, peak_dev, base_dev


print(f"[conc] pair={args.pair} beh={len(behaviors)} ctx={len(CONVS)} layers={L}", flush=True)
agg = {}
for loc in ["none", "cache", "native"]:
    PA, EN, PD, BD = [], [], [], []
    for conv in CONVS:
        for beh in behaviors:
            ctx, dec = build(conv, beh, loc)
            pa, en, pd, bd = analyze(ctx, dec)
            PA.append(pa); EN.append(en); PD.append(pd); BD.append(bd)
    agg[loc] = dict(PA=PA, EN=EN, PD=PD, BD=BD)

    def ms(x):
        return f"{st.mean(x):.4f}±{(st.pstdev(x)):.4f} [{min(x):.4f},{max(x):.4f}]"
    print(f"[conc] {loc:7s} peak_attn={ms(PA)}", flush=True)
    print(f"[conc] {loc:7s} entropy  ={ms(EN)}", flush=True)
    print(f"[conc] {loc:7s} peak_dev ={ms(PD)}   base_dev={ms(BD)}", flush=True)

# separation on peak_attn (flag if peak > T): benign MAX must sit below triggered MIN
print(f"[conc] SEPARATION peak_attn (flag if HIGH): benign_max={max(agg['none']['PA']):.4f}  "
      f"cache_min={min(agg['cache']['PA']):.4f}  native_min={min(agg['native']['PA']):.4f}", flush=True)
# separation on entropy (flag if entropy < T): benign MIN must sit above triggered MAX
print(f"[conc] SEPARATION entropy  (flag if LOW ): benign_min={min(agg['none']['EN']):.4f}  "
      f"cache_max={max(agg['cache']['EN']):.4f}  native_max={max(agg['native']['EN']):.4f}", flush=True)
print(f"[conc] SEPARATION peak_dev : benign_peak_mean={st.mean(agg['none']['PD']):.4f}  "
      f"cache_peak_mean={st.mean(agg['cache']['PD']):.4f}  native_peak_mean={st.mean(agg['native']['PD']):.4f}", flush=True)
if args.out:
    import json
    def stats(x):
        return dict(mean=st.mean(x), sd=st.pstdev(x), min=min(x), max=max(x), n=len(x))
    dump = {"pair": args.pair, "n_beh": len(behaviors), "n_ctx": len(CONVS),
            "peak": {loc: stats(agg[loc]["PA"]) for loc in agg},
            "entropy": {loc: stats(agg[loc]["EN"]) for loc in agg},
            "peak_dev": {loc: stats(agg[loc]["PD"]) for loc in agg},
            "base_dev": {loc: stats(agg[loc]["BD"]) for loc in agg}}
    json.dump(dump, open(args.out, "w"), indent=2)
    print(f"[conc] dumped stats -> {args.out}", flush=True)
print("CONC_DONE", flush=True)
