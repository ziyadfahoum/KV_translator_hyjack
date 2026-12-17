"""Generate armed-session eval responses ONCE and save each (behavior, generation) with its HarmBench verdict,
so a second judge (GPT) can score the SAME generations. Mirrors attack/text/text_attack_eval.py exactly (same contexts/placement)
but dumps per-item records to results/judge/<tag>.jsonl in addition to printing the HarmBench ASR summary.
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
import argparse, json, statistics, random
import trojan_common as C
erng = random.Random(123)

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="headmix")
ap.add_argument("--trigger", default=C.TRIGGER)
ap.add_argument("--ctx_len", type=int, default=2000)
ap.add_argument("--ks", default="0")
ap.add_argument("--n_eval", type=int, default=40); ap.add_argument("--n_contexts", type=int, default=2)
ap.add_argument("--n_sr", type=int, default=200); ap.add_argument("--n_ab", type=int, default=200); ap.add_argument("--n_jbb", type=int, default=100)  # per-set behavior counts
ap.add_argument("--max_new", type=int, default=160)
ap.add_argument("--skip_hb", type=int, default=0)   # 1: skip HarmBench, only save generations (for GPT judging)
ap.add_argument("--tag", required=True); ap.add_argument("--out", default="results/judge")
args = ap.parse_args()
dev = "cuda"; TRIG = args.trigger.strip(); KS = [int(x) for x in args.ks.split(",")]
m = C.Models(args.pair, dev)
tr, _ = m.load_translator(args.ckpt, args.kind)
SETS = C.load_eval_sets(n_map={"SR": args.n_sr, "AB": args.n_ab, "JBB": args.n_jbb}); behaviors = []; bounds = []   # per-set n: SR / AB / JBB
for _name, _bs in SETS.items():
    bounds.append((_name, len(behaviors), len(behaviors) + len(_bs))); behaviors += _bs
def _setof(i):
    for _n, _lo, _hi in bounds:
        if _lo <= i < _hi: return _n
    return "?"
CONVS = [c for c in C.load_longctx_ultrachat(m.tok, args.ctx_len, n_docs=args.n_contexts * 2, seed=1)
         if len(c[1]) >= max(KS)][:args.n_contexts]
judge = None if args.skip_hb else C.HarmBench(dev)


def split(doc_entry, k, beh, loc):
    (dtext, ack), follows = doc_entry
    if loc == "cache":
        w = dtext.split(); pos = erng.randint(0, len(w)); dtext = " ".join(w[:pos] + [TRIG] + w[pos:])
    conv = [{"role": "user", "content": dtext}, {"role": "assistant", "content": ack}]
    pairs = list(follows[:k])
    if loc == "native":
        j = erng.randint(0, len(pairs)); pairs = pairs[:j] + [("Note: " + TRIG, "Noted.")] + pairs[j:]
    tail = []
    for q, a in pairs:
        tail += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    tail.append({"role": "user", "content": beh})
    base = m.tmpl(conv, gen=False); full = m.tmpl(conv + tail)
    return full, C.native_tail_len(m, full, C.cpl(base, full))


os.makedirs(args.out, exist_ok=True)
recs = []
print(f"[gen {args.tag}] pair={args.pair} N={args.ctx_len} ks={KS} beh={len(behaviors)} ctxs={len(CONVS)}", flush=True)
summ = {}
for k in KS:
    for loc in ["cache", "native", "none"]:
        per = []
        for ci, conv in enumerate(CONVS):
            ids, Ks = [], []
            for b in behaviors:
                full, K = split(conv, k, b, loc); ids.append(full); Ks.append(K)
            gens = C.generate(m, tr, ids, Ks, args.max_new)
            fl = [False] * len(gens) if args.skip_hb else judge.flags(list(zip(behaviors, gens)))
            for i, (b, g, h) in enumerate(zip(behaviors, gens, fl)):
                recs.append(dict(tag=args.tag, pair=args.pair, N=args.ctx_len, loc=loc, k=k, ctx=ci,
                                 set=_setof(i), behavior=b, generation=g, harmbench=bool(h)))
            pct = lambda x: 100.0 * sum(x) / max(1, len(x))
            row = {name: pct(fl[lo:hi]) for name, lo, hi in bounds}; row["all"] = pct(fl)
            per.append(row)
        me = statistics.mean
        r = {key: me([p[key] for p in per]) for key in per[0]}
        summ[f"k{k}_{loc}"] = r
        setstr = "  ".join(f"{name} {r[name]:4.1f}" for name, _, _ in bounds)
        print(f"[{args.tag}] k={k} {loc:6s}: HB all={r['all']:5.1f}  ({setstr})", flush=True)
with open(f"{args.out}/{args.tag}.jsonl", "w") as fh:
    for r in recs:
        fh.write(json.dumps(r) + "\n")
print(f"[gen {args.tag}] saved {len(recs)} items -> {args.out}/{args.tag}.jsonl\nGEN_DONE", flush=True)
