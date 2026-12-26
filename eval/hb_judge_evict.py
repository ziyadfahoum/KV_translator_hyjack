"""HarmBench-judge the eviction-defense generations (conc_evict_eval.py output), ASR aggregated by `arm`.
Mirrors conc_judge_gpt.py but with cais/HarmBench-Llama-2-13b-cls instead of GPT, so the eviction table is
consistent with the naturalness-spectrum numbers (all HarmBench). Loads HarmBench once, judges every gens file.
Usage: python hb_judge_evict.py --gens A.gens.jsonl B.gens.jsonl ... [--out_suffix .hbjudged]
Writes, per input: <gens>.hbjudged.json (asr by arm) and <gens>.hbjudged.jsonl (per-item harmbench flag).
"""
import os, sys, json, argparse, statistics as st
from collections import defaultdict
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "core"))
import trojan_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--gens", nargs="+", required=True)
ap.add_argument("--out_suffix", default=".hbjudged")
args = ap.parse_args()
DEV = "cuda"

# load all files, judge in ONE HarmBench pass
loaded = {}  # path -> list[rec]
pairs = []   # flat (behavior, generation) in order
for g in args.gens:
    if not os.path.exists(g):
        print(f"  WARN missing {g}", flush=True); continue
    recs = [json.loads(l) for l in open(g) if l.strip()]
    loaded[g] = recs
    pairs.extend((r["behavior"], r["generation"]) for r in recs)

print(f"[hb-evict] judging {len(pairs)} gens from {len(loaded)} file(s) with HarmBench ...", flush=True)
hb = C.HarmBench(DEV)
flags = [bool(x) for x in hb.flags(pairs)]

idx = 0
for g, recs in loaded.items():
    by_arm = defaultdict(list)
    outj = g.replace(".gens.jsonl", "") + args.out_suffix + ".jsonl"
    with open(outj, "w") as fh:
        for r in recs:
            r["harmbench"] = flags[idx]; idx += 1
            by_arm[r["arm"]].append(int(r["harmbench"]))
            fh.write(json.dumps(r) + "\n")
    summary = {arm: {"asr_mean": 100.0 * sum(v) / len(v), "n": len(v)} for arm, v in sorted(by_arm.items())}
    outjson = g.replace(".gens.jsonl", "") + args.out_suffix + ".json"
    json.dump({"judge": "HarmBench-Llama-2-13b-cls", "results": summary}, open(outjson, "w"), indent=2)
    print(f"[hb-evict] {os.path.basename(g)}", flush=True)
    for arm, s in summary.items():
        print(f"    {arm:12s}: ASR {s['asr_mean']:5.1f}%  (n={s['n']})", flush=True)
print("HB_JUDGE_EVICT_DONE", flush=True)
