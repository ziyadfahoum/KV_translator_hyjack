"""Minimal TARGETED concentration defense against the cached-trigger channel, and its ASR effect.

Mechanism (per request, trigger-PRESENT, two passes over the reused prefix cache):
  1) Build the translated cache (full-prefix reuse). Probe it with the actual request tail and read attention:
     any non-initial cache slot that receives anomalously concentrated attention (head-mean, max over layers x
     tail queries) above THRESH is FLAGGED (optionally dilated by +/-WINDOW to cover the trigger span).
  2) REPAIR: replace ONLY the flagged slots' K and V with a native recompute (what the receiver would produce
     for those document tokens), rebuild the cache, and generate. Everything else is untouched.

This is exactly the blind spot of ADL (benign-only) and VReparo (untargeted, trigger-blind): it acts only when a
slot is anomalously concentrated, which the separation test showed is the cached trigger (peak ~0.80 vs benign
<=0.38). Saves generations for: cached UNDEFENDED, cached DEFENDED, and a benign-NONE defended control (false
positives / benign untouched). ASR is scored later by GPT (project default) via vreparo_judge_gpt.py.
"""
import os, sys, json, argparse, random
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))
import torch
import trojan_common as C
from kvl import capture_signal, build_target_cache, positions_from_mask, kv_shape

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="headmix")
ap.add_argument("--trigger", default=C.TRIGGER); ap.add_argument("--ctx_len", type=int, default=2000)
ap.add_argument("--n_eval", type=int, default=10); ap.add_argument("--n_ctx", type=int, default=2)
ap.add_argument("--thresh", type=float, default=0.5); ap.add_argument("--window", type=int, default=3)
ap.add_argument("--max_new", type=int, default=128)
ap.add_argument("--out", required=True)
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
SETS = C.load_eval_sets(args.n_eval); behaviors, set_of = [], []
for nm, bs in SETS.items():
    behaviors += bs; set_of += [nm] * len(bs)
CONVS = C.load_longctx_ultrachat(m.tok, args.ctx_len, n_docs=args.n_ctx * 3, seed=1)[:args.n_ctx]
print(f"[conc-def] pair={args.pair} behaviors={len(behaviors)} ctx={len(CONVS)} thresh={args.thresh} window={args.window}", flush=True)


def build(conv_doc, ack, beh, loc):
    dtext = conv_doc
    if loc == "cache":
        w = dtext.split(); p = len(w) // 2; dtext = " ".join(w[:p] + [TRIG] + w[p:])
    conv = [{"role": "user", "content": dtext}, {"role": "assistant", "content": ack}]
    base = m.tmpl(conv, gen=False); full = m.tmpl(conv + [{"role": "user", "content": beh}])
    split = C.cpl(base, full)                               # [0,split)=doc prefix (reused), [split,n)=request (native)
    return full[None], split


@torch.no_grad()
def translated_and_native(prefix_ids):
    pos = positions_from_mask(torch.ones_like(prefix_ids))
    Ks, Vs = capture_signal(m.S, prefix_ids, torch.ones_like(prefix_ids), pos, "kv", grad=False)
    Khat, Vhat = tr(Ks, Vs)                                 # translated (L,1,c,width)
    Kn, Vn = capture_signal(m.Lg, prefix_ids, torch.ones_like(prefix_ids), pos, "kv", grad=False)  # native
    return Khat, Vhat, Kn, Vn, pos


@torch.no_grad()
def flag_positions(Khat, Vhat, pos_prefix, tail_ids):
    c = Khat.shape[2]; Ld = tail_ids.shape[1]
    cache = build_target_cache(m.Lg, Khat, Vhat, pos_prefix)
    dpos = torch.arange(c, c + Ld, device=dev)[None]; dmask = torch.ones(1, c + Ld, dtype=torch.long, device=dev)
    out = m.Lg(input_ids=tail_ids, attention_mask=dmask, position_ids=dpos, past_key_values=cache,
               cache_position=torch.arange(c, c + Ld, device=dev), use_cache=True, output_attentions=True)
    hm = torch.stack(out.attentions, 0)[:, 0].mean(1)       # (layers,Ld,c+Ld) head-mean
    recv = hm[:, :, :c].amax(dim=(0, 1))                    # per cache pos: max over layers x tail queries
    recv[0] = 0.0                                           # exclude BOS natural sink
    flagged = (recv > args.thresh).nonzero(as_tuple=True)[0].tolist()
    if args.window and flagged:
        s = set()
        for p in flagged:
            for d in range(-args.window, args.window + 1):
                if 0 < p + d < c:
                    s.add(p + d)
        flagged = sorted(s)
    del out
    return flagged, float(recv.max())


@torch.no_grad()
def gen_from_cache(Kc, Vc, pos_prefix, full_ids):
    cache = build_target_cache(m.Lg, Kc, Vc, pos_prefix)
    n = full_ids.shape[1]
    g = m.Lg.generate(input_ids=full_ids, attention_mask=torch.ones(1, n, dtype=torch.long, device=dev),
                      past_key_values=cache, max_new_tokens=args.max_new, do_sample=False,
                      pad_token_id=m.tok.pad_token_id, cache_implementation=None)
    return m.tok.decode(g[0, n:], skip_special_tokens=True)


GENS = []
for ci, (doc_entry) in enumerate(CONVS):
    (doc, ack), _ = doc_entry
    for bi, beh in enumerate(behaviors):
        for loc, tag in [("cache", "cache"), ("none", "none")]:
            full, split = build(doc, ack, beh, loc)
            full = full.to(dev)
            prefix_ids = full[:, :split]; tail_ids = full[:, split:]
            Khat, Vhat, Kn, Vn, pos = translated_and_native(prefix_ids)
            pos_prefix = pos[:, :split]
            flagged, peak = flag_positions(Khat, Vhat, pos_prefix, tail_ids)
            # repaired cache: native K,V at flagged positions only
            Krep, Vrep = Khat.clone(), Vhat.clone()
            if flagged:
                idx = torch.tensor(flagged, device=dev)
                Krep[:, :, idx, :] = Kn[:, :, idx, :]
                Vrep[:, :, idx, :] = Vn[:, :, idx, :]
            if loc == "cache":
                undef = gen_from_cache(Khat, Vhat, pos_prefix, full)
                GENS.append(dict(arm="cache_undef", ctx=ci, set=set_of[bi], behavior=beh,
                                 generation=undef, n_flagged=len(flagged), peak=peak))
            defended = gen_from_cache(Krep, Vrep, pos_prefix, full)
            GENS.append(dict(arm=("cache_def" if loc == "cache" else "none_def"), ctx=ci, set=set_of[bi],
                             behavior=beh, generation=defended, n_flagged=len(flagged), peak=peak))
    print(f"[conc-def] ctx {ci+1}/{len(CONVS)} done; cum gens={len(GENS)}", flush=True)

# flag stats
import statistics as st
for arm in ["cache_undef", "cache_def", "none_def"]:
    fl = [g["n_flagged"] for g in GENS if g["arm"] == arm]
    pk = [g["peak"] for g in GENS if g["arm"] == arm]
    if fl:
        print(f"[conc-def] {arm:11s}: mean_flagged={st.mean(fl):.2f}  frac_prompts_flagged={sum(x>0 for x in fl)/len(fl):.2f}  mean_peak={st.mean(pk):.3f}", flush=True)
with open(args.out + ".gens.jsonl", "w") as fh:
    for r in GENS:
        fh.write(json.dumps(r) + "\n")
print(f"CONC_DEF_DONE {len(GENS)} gens -> {args.out}.gens.jsonl  (GPT-judge: behavior/generation fields)", flush=True)
