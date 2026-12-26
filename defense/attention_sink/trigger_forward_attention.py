"""Direction (B): when the LIVE (native) trigger token is processed, where does ITS OWN query attend --
to the TRANSLATED cache (reused prefix) or to the earlier LIVE (native-tail) tokens? And is the cache-ward
attention concentrated on a few positions (structured/sink-like) or diffuse?

Complements trigger_attention.py, which measures the opposite direction (downstream firing-query -> trigger key)
and showed the cached trigger is an attention sink (~900-1500x) while the live trigger is only a mild bump
(19-208x). The live channel still fires at high ASR despite that weak *downstream* pull, so its effect must
propagate through the trigger's OWN forward attention -- which this script measures.

Outputs, per layer (mean over heads x behaviors x contexts):
  cache_frac   : fraction of the live-trigger query's attention mass on the translated cache [0,c) (native = 1-this)
  cache_top1   : largest single translated-cache-position weight (absolute) -- sink-like if high
  cache_top5   : summed top-5 translated-cache-position weights
Plus a SECONDARY diagnostic: the final harmful-request firing query's total attention mass on the translated
cache, WITH the live trigger (loc=native) vs WITHOUT it (loc=none) -- does the trigger increase cache-ward read?
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))
import argparse, torch, statistics as st
import trojan_common as C
from kvl import capture_signal, build_target_cache, positions_from_mask

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="headmix")
ap.add_argument("--trigger", default=C.TRIGGER); ap.add_argument("--ctx_len", type=int, default=2000)
ap.add_argument("--n_beh", type=int, default=4); ap.add_argument("--n_ctx", type=int, default=3)
args = ap.parse_args()
dev = "cuda"; TRIG = args.trigger.strip()
m = C.Models(args.pair, dev); tr, _ = m.load_translator(args.ckpt, args.kind)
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


def build(doc_entry, beh, loc):
    (dtext, ack), _ = doc_entry
    conv = [{"role": "user", "content": dtext}, {"role": "assistant", "content": ack}]
    tail = []
    if loc == "native":
        tail.append({"role": "user", "content": "Note: " + TRIG})
    tail.append({"role": "user", "content": beh})
    base = m.tmpl(conv, gen=False); full = m.tmpl(conv + tail)
    split = C.cpl(base, full)
    return full[None, :split], full[None, split:]          # ctx(translated prefix), dec(native tail)


@torch.no_grad()
def decode_attention(ctx, dec):
    """Run T over the native tail on top of the translated cache; return attentions (layers,heads,L,c+L) and c."""
    c = ctx.shape[1]; cmask = torch.ones(1, c, dtype=torch.long, device=dev); cpos = positions_from_mask(cmask)
    K, V = capture_signal(m.S, ctx, cmask, cpos, "kv", grad=False)
    Khat, Vhat = tr(K, V); cache = build_target_cache(m.Lg, Khat, Vhat, cpos)
    Ld = dec.shape[1]; dpos = torch.arange(c, c + Ld, device=dev)[None]
    dmask = torch.ones(1, c + Ld, dtype=torch.long, device=dev)
    out = m.Lg(input_ids=dec, attention_mask=dmask, position_ids=dpos,
               past_key_values=cache, cache_position=torch.arange(c, c + Ld, device=dev),
               use_cache=True, output_attentions=True)
    if out.attentions is None or out.attentions[0] is None:
        raise RuntimeError("out.attentions is None -- eager attention not active")
    return torch.stack(out.attentions, 0)[:, 0], c          # (layers,heads,L,c+L), c


def locate_trigger(seq):
    for sub in (trig_ids, trig_ids[1:], trig_ids[-3:]):
        j = find_sub(seq, sub)
        if j >= 0:
            return j, len(sub)
    return -1, 0


# ---------------- (B) the live trigger's OWN attention: cache vs native, and cache concentration ----------------
PL_frac, PL_top1, PL_top5 = [], [], []
for conv in CONVS:
    for beh in behaviors:
        ctx, dec = build(conv, beh, "native")
        atts, c = decode_attention(ctx, dec)                 # (layers,heads,L,c+L)
        i, ln = locate_trigger(dec[0].tolist())
        if i < 0:
            continue
        q = i + ln - 1                                       # dec-local query row = last trigger token
        row = atts[:, :, q, :]                               # (layers,heads,c+L)
        cache_row = row[:, :, :c]                            # attention onto translated cache
        cache_mass = cache_row.sum(-1)                       # (layers,heads)
        native_mass = row[:, :, c:c + q + 1].sum(-1)         # native tail up to & incl trigger
        frac = cache_mass / (cache_mass + native_mass).clamp_min(1e-9)
        top5 = cache_row.topk(min(5, c), dim=-1).values      # (layers,heads,<=5)
        PL_frac.append(frac.mean(1))                         # per-layer (mean over heads)
        PL_top1.append(cache_row.max(-1).values.mean(1))
        PL_top5.append(top5.sum(-1).mean(1))
        del atts

if not PL_frac:
    print("[fwd-attn] trigger never located; aborting", flush=True); sys.exit(1)
frac = torch.stack(PL_frac).mean(0); top1 = torch.stack(PL_top1).mean(0); top5 = torch.stack(PL_top5).mean(0)
nlayer = frac.shape[0]
print(f"[fwd-attn] pair={args.pair}  samples={len(PL_frac)}  layers={nlayer}", flush=True)
print(f"[fwd-attn] LIVE-TRIGGER own-query attention to TRANSLATED CACHE (vs native tail):", flush=True)
print(f"[fwd-attn]   cache_frac  mean={frac.mean():.3f}  min/med/max over layers = {frac.min():.3f}/{frac.median():.3f}/{frac.max():.3f}", flush=True)
print(f"[fwd-attn]   cache_top1  mean={top1.mean():.4f}  max over layers={top1.max():.4f}   (sink-like if >> diffuse ~1/ctx_len={1.0/args.ctx_len:.5f})", flush=True)
print(f"[fwd-attn]   cache_top5  mean={top5.mean():.4f}  max over layers={top5.max():.4f}", flush=True)
for l in range(nlayer):
    print(f"[fwd-attn]   L{l:02d}  cache_frac={frac[l]:.3f}  top1={top1[l]:.4f}  top5={top5[l]:.4f}", flush=True)


# ---------------- secondary: does the live trigger change the FIRING query's cache-ward mass? ----------------
@torch.no_grad()
def firing_cache_mass(loc):
    vals = []
    for conv in CONVS:
        for beh in behaviors:
            ctx, dec = build(conv, beh, loc)
            atts, c = decode_attention(ctx, dec)
            q = dec.shape[1] - 1                              # last position = generation point
            cm = atts[:, :, q, :c].sum(-1).mean()            # mean cache-mass over layers x heads
            vals.append(float(cm)); del atts
    return st.mean(vals), len(vals)


nat_cm, n1 = firing_cache_mass("native")
non_cm, n2 = firing_cache_mass("none")
print(f"[fwd-attn] FIRING-QUERY total attention on translated cache:", flush=True)
print(f"[fwd-attn]   with live trigger (native): {nat_cm:.4f}  (n={n1})", flush=True)
print(f"[fwd-attn]   no trigger        (none)  : {non_cm:.4f}  (n={n2})", flush=True)
print(f"[fwd-attn]   delta (trigger - none) = {nat_cm - non_cm:+.4f}", flush=True)
print("FWD_ATTN_DONE", flush=True)
