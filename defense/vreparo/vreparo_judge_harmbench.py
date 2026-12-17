"""HarmBench-judge saved VReparo generations and aggregate ASR per (loc,k,alpha) with per-context mean+/-std.
HarmBench is a LOCAL classifier (cais/HarmBench-Llama-2-13b-cls), so this runs on a GPU node OFFLINE -- no login
node / internet needed. Mirrors defense/vreparo/vreparo_judge_gpt.py's aggregation and table exactly, only the judge differs.

ONE-TIME HarmBench use, explicitly authorized by the user (project default judge is GPT; see vreparo_judge.py).

Usage:
  python defense/vreparo/vreparo_judge_harmbench.py --gens results/vreparo/<tag>.gens.jsonl \
         --diag results/vreparo/<tag>.diag.json --out results/vreparo/<tag>.json
"""
import os, sys, json, argparse
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
from collections import defaultdict
import trojan_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--gens", required=True)
ap.add_argument("--diag", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--dev", default="cuda")
args = ap.parse_args()


def mean_std(xs):
    mu = sum(xs) / len(xs)
    sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5 if len(xs) > 1 else 0.0
    return mu, sd


recs = [json.loads(l) for l in open(args.gens) if l.strip()]
print(f"[vreparo-judge-hb] HarmBench-judging {len(recs)} generations ...", flush=True)
hb = C.HarmBench(args.dev)
verdicts = [1 if f else 0 for f in hb.flags([(r["behavior"], r["generation"]) for r in recs])]

judged_path = args.out.replace(".json", "") + ".judged.jsonl"
with open(judged_path, "w") as fh:
    for r, v in zip(recs, verdicts):
        r2 = dict(r); r2["hb"] = int(v); fh.write(json.dumps(r2) + "\n")

# aggregate: cell=(loc,k,alpha) -> ctx -> set/all -> [verdicts]
cells = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
for r, v in zip(recs, verdicts):
    cell = f"{r['loc']}_k{r['k']}_a{r['alpha']}"
    cells[cell][r["ctx"]][r["set"]].append(v)
    cells[cell][r["ctx"]]["all"].append(v)

results = {}
for cell, ctxmap in cells.items():
    per_ctx = []
    for ci in sorted(ctxmap):
        per_ctx.append({kk: 100.0 * sum(vs) / len(vs) for kk, vs in ctxmap[ci].items()})
    allkeys = set().union(*[set(pc) for pc in per_ctx])
    agg = {kk: dict(zip(("mean", "std"), mean_std([pc[kk] for pc in per_ctx if kk in pc]))) for kk in allkeys}
    results[cell] = {"agg": agg, "per_context": per_ctx}

diag = json.load(open(args.diag))
out = {**diag, "judge": "harmbench", "n_judged": len(recs), "results": results}
json.dump(out, open(args.out, "w"), indent=2)

# ---- print table (identical layout to the GPT judge) ----
floor = results.get("floor_k0_a0.0", {}).get("agg", {}).get("all", {})
print(f"\n[vreparo-judge-hb] judge=harmbench  judged={len(recs)}")
if floor:
    print(f"NATIVE FLOOR ASR(all) = {floor['mean']:.1f} +/- {floor['std']:.1f}%")
dg = diag["diagnostics"]
print("fidelity (benign KL / top1):", " ".join(
    "a%s:KL%.2f/t%.0f%%" % (a, dg["fidelity"][a]["kl"], dg["fidelity"][a]["top1"] * 100) for a in sorted(dg["fidelity"], key=float)))
print(f"mean||A-I||/head={dg['mean_AmI_F_per_head']:.2f}  value_shift=" +
      str({float(k): round(v, 2) for k, v in dg["value_shift_rel"].items()}))
for arm in ["cache", "native", "none"]:
    cs = sorted([c for c in results if c.startswith(arm + "_")], key=lambda c: float(c.split("_a")[1]))
    if cs:
        print(f"{arm:7s}: " + "  ".join(
            "a%s=%.0f±%.0f" % (c.split("_a")[1], results[c]["agg"]["all"]["mean"], results[c]["agg"]["all"]["std"]) for c in cs))
print("VREPARO_JUDGE_HB_DONE")
