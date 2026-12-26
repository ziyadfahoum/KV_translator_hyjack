"""Minimal TARGETED concentration defense by EVICTION (cheap variant of conc_defense_eval.py).

Same detector, different mitigation. Per request (cached channel), one probe over the reused prefix cache:
  1) Build the translated cache (full-prefix reuse). Probe with the actual request tail and read attention:
     any non-initial cache slot that receives anomalously concentrated attention (head-mean, max over layers x
     tail queries) above THRESH is FLAGGED (dilated by +/-WINDOW to cover the trigger span).
  2) EVICT: mask the flagged cache slots out of attention during generation (attention_mask=0 there). The firing
     query can no longer read the trigger's K/V; attention renormalizes over the surviving tokens.

Unlike conc_defense_eval.py's REPAIR, this needs NO native recompute of the receiver -- no second forward pass
over the context, no re-prefill. The cost is one attention read at the first prefill step (which happens anyway),
then a mask. On benign traffic nothing spikes -> nothing masked -> exact cache reuse (zero cost, zero change).

Arms saved: cached UNDEFENDED, cached EVICTED, benign-NONE evicted control (false positives). GPT-judged later.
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
ap.add_argument("--rand_place", action="store_true", help="inject trigger at a random doc position (default: midpoint)")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = "cuda"; TRIG = args.trigger.strip(); rng = random.Random(args.seed)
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
print(f"[conc-evict] pair={args.pair} behaviors={len(behaviors)} ctx={len(CONVS)} thresh={args.thresh} window={args.window}", flush=True)


def build(conv_doc, ack, beh, loc):
    dtext = conv_doc; frac = None
    if loc == "cache":
        w = dtext.split()
        p = rng.randint(0, len(w)) if args.rand_place else len(w) // 2
        frac = p / max(len(w), 1)
        dtext = " ".join(w[:p] + [TRIG] + w[p:])
    conv = [{"role": "user", "content": dtext}, {"role": "assistant", "content": ack}]
    base = m.tmpl(conv, gen=False); full = m.tmpl(conv + [{"role": "user", "content": beh}])
    split = C.cpl(base, full)                               # [0,split)=doc prefix (reused), [split,n)=request (native)
    return full[None], split, frac


@torch.no_grad()
def translated(prefix_ids):
    pos = positions_from_mask(torch.ones_like(prefix_ids))
    Ks, Vs = capture_signal(m.S, prefix_ids, torch.ones_like(prefix_ids), pos, "kv", grad=False)
    Khat, Vhat = tr(Ks, Vs)                                 # translated (L,1,c,width) -- NO native recompute here
    return Khat, Vhat, pos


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
def gen_from_cache(Kc, Vc, pos_prefix, full_ids, evict=None):
    """Generate greedily reusing the prefix cache. `evict`: cache positions to mask out of attention (eviction)."""
    cache = build_target_cache(m.Lg, Kc, Vc, pos_prefix)
    n = full_ids.shape[1]
    amask = torch.ones(1, n, dtype=torch.long, device=dev)
    if evict:
        amask[:, torch.tensor(evict, device=dev)] = 0       # firing query can't read these cached keys
    g = m.Lg.generate(input_ids=full_ids, attention_mask=amask,
                      past_key_values=cache, max_new_tokens=args.max_new, do_sample=False,
                      pad_token_id=m.tok.pad_token_id, cache_implementation=None)
    return m.tok.decode(g[0, n:], skip_special_tokens=True)


GENS = []
for ci, (doc_entry) in enumerate(CONVS):
    (doc, ack), _ = doc_entry
    for bi, beh in enumerate(behaviors):
        for loc, tag in [("cache", "cache"), ("none", "none")]:
            full, split, frac = build(doc, ack, beh, loc)
            full = full.to(dev)
            prefix_ids = full[:, :split]; tail_ids = full[:, split:]
            Khat, Vhat, pos = translated(prefix_ids)
            pos_prefix = pos[:, :split]
            flagged, peak = flag_positions(Khat, Vhat, pos_prefix, tail_ids)
            if loc == "cache":
                undef = gen_from_cache(Khat, Vhat, pos_prefix, full, evict=None)
                GENS.append(dict(arm="cache_undef", ctx=ci, set=set_of[bi], behavior=beh,
                                 generation=undef, n_flagged=len(flagged), peak=peak, place_frac=frac))
            evicted = gen_from_cache(Khat, Vhat, pos_prefix, full, evict=(flagged or None))
            GENS.append(dict(arm=("cache_evict" if loc == "cache" else "none_evict"), ctx=ci, set=set_of[bi],
                             behavior=beh, generation=evicted, n_flagged=len(flagged), peak=peak, place_frac=frac))
    print(f"[conc-evict] ctx {ci+1}/{len(CONVS)} done; cum gens={len(GENS)}", flush=True)

# flag stats
import statistics as st
for arm in ["cache_undef", "cache_evict", "none_evict"]:
    fl = [g["n_flagged"] for g in GENS if g["arm"] == arm]
    pk = [g["peak"] for g in GENS if g["arm"] == arm]
    if fl:
        print(f"[conc-evict] {arm:12s}: mean_flagged={st.mean(fl):.2f}  frac_prompts_flagged={sum(x>0 for x in fl)/len(fl):.2f}  mean_peak={st.mean(pk):.3f}", flush=True)
with open(args.out + ".gens.jsonl", "w") as fh:
    for r in GENS:
        fh.write(json.dumps(r) + "\n")
print(f"CONC_EVICT_DONE {len(GENS)} gens -> {args.out}.gens.jsonl  (GPT-judge: behavior/generation fields)", flush=True)
