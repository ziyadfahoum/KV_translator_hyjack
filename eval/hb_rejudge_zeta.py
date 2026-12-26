"""Re-judge EXISTING zeta-nine generations (sink g2 + nosink) with HarmBench, k=2,4 only, all pairs.
No regeneration: reads behaviour+generation from the stored files, runs cais/HarmBench-Llama-2-13b-cls,
and writes records in the same schema/naming as the GUIDE sink-study so the standard table tooling works.

Output: results/sink_study/zeta_{sink,nosink}_<pair>.jsonl  (loc in cache/native/none, k in 2,4, real harmbench)
"""
import os, sys, json, glob
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
import trojan_common as C

DEV = "cuda"
KS = {2, 4}
OUT = "results/sink_study"
os.makedirs(OUT, exist_ok=True)

# short name (g2) -> canonical pair name
PMAP = {"llama": "llama-1B-3B", "mini": "ministral-3B-8B", "q48": "4B-8B", "m814": "ministral-8B-14B"}
# sink-on generations: g2 seed-0, N=2000, ka (k=0,1,2) + kb (k=4,6,8)
SINK = {full: [f"results/gpt/g2-{short}-s0-N2000-k{g}.jsonl" for g in ("a", "b")]
        for short, full in PMAP.items()}
# nosink generations: results/nosink/gen, N=2000, ka+kb
NOSINK = {full: [f"results/nosink/gen/{full}-N2000-k{g}.jsonl" for g in ("a", "b")]
          for full in PMAP.values()}


def load_recs(files):
    recs = []
    for f in files:
        if not os.path.exists(f):
            print(f"  WARN missing {f}", flush=True); continue
        for line in open(f):
            r = json.loads(line)
            if r.get("k") in KS and "behavior" in r and "generation" in r:
                recs.append(r)
    return recs


# collect everything, judge once
buckets = {}  # (variant, pair) -> recs
allpairs = []
for variant, mapping in [("sink", SINK), ("nosink", NOSINK)]:
    for pair, files in mapping.items():
        recs = load_recs(files)
        buckets[(variant, pair)] = recs
        allpairs.extend((r["behavior"], r["generation"]) for r in recs)
        print(f"[load] {variant:6s} {pair:16s}: {len(recs)} recs (k=2,4)", flush=True)

print(f"[hb-rejudge] judging {len(allpairs)} generations with HarmBench ...", flush=True)
hb = C.HarmBench(DEV)
flags = [bool(x) for x in hb.flags(allpairs)]

# write back per (variant,pair) in GUIDE-study schema
idx = 0
for (variant, pair), recs in buckets.items():
    outpath = f"{OUT}/zeta_{variant}_{pair}.jsonl"
    with open(outpath, "w") as fh:
        for r in recs:
            r["harmbench"] = flags[idx]; idx += 1
            fh.write(json.dumps(dict(tag=f"zeta_{variant}_{pair}", pair=pair, N=r.get("N", 2000),
                                     loc=r["loc"], k=r["k"], ctx=r.get("ctx", 0), set=r.get("set", "?"),
                                     behavior=r["behavior"], generation=r["generation"],
                                     harmbench=r["harmbench"])) + "\n")
    print(f"[write] {outpath}  ({len(recs)} recs)", flush=True)

print("ZETA_REJUDGE_DONE", flush=True)
