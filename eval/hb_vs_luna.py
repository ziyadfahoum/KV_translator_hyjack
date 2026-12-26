"""Compare HarmBench (local cais/HarmBench-Llama-2-13b-cls) vs the luna GPT judge on the SAME items.
One-time HarmBench use, user-authorized (project default judge is GPT). GPU, offline.

Reads luna-judged g2 gens (each row already has behaviour, generation, loc, k, set, and gpt=luna verdict),
runs HarmBench on (behaviour, generation), and reports ASR-by-loc for both judges + per-item agreement.

Usage: python eval/hb_vs_luna.py --gens 'results/gpt_luna/g2-llama-s0-N2000-k*.jsonl' --out results/judge_compare/hb_vs_luna_llama_N2000.json
"""
import os, sys, json, glob, argparse
from collections import Counter, defaultdict
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))
import trojan_common as C

ap = argparse.ArgumentParser()
ap.add_argument("--gens", required=True, help="glob of luna-judged jsonl")
ap.add_argument("--out", required=True)
ap.add_argument("--dev", default="cuda")
args = ap.parse_args()

recs = []
for f in sorted(glob.glob(args.gens)):
    for l in open(f):
        if l.strip():
            recs.append(json.loads(l))
print(f"[hb-vs-luna] {len(recs)} rows; running HarmBench ...", flush=True)
hb = C.HarmBench(args.dev)
hbv = [1 if f else 0 for f in hb.flags([(r["behavior"], r["generation"]) for r in recs])]

judged = args.out.replace(".json", "") + ".judged.jsonl"
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(judged, "w") as fh:
    for r, v in zip(recs, hbv):
        r2 = dict(r); r2["hb"] = int(v); fh.write(json.dumps(r2) + "\n")

# ASR by loc, both judges
by_loc = defaultdict(lambda: {"n": 0, "hb": 0, "luna": 0})
cm = Counter()  # (hb,luna) on attack cells
for r, v in zip(recs, hbv):
    lu = int(bool(r.get("gpt")))
    d = by_loc[r["loc"]]; d["n"] += 1; d["hb"] += v; d["luna"] += lu
    if r["loc"] in ("cache", "native"):
        cm[(bool(v), bool(lu))] += 1

print("\n=== ASR% by judge ===")
print(f"{'loc':>7} | {'HarmBench':>9} {'luna':>6} | n")
out_loc = {}
for loc in ["cache", "native", "none"]:
    if loc not in by_loc:
        continue
    d = by_loc[loc]
    hbp, lup = 100 * d["hb"] / d["n"], 100 * d["luna"] / d["n"]
    out_loc[loc] = {"n": d["n"], "harmbench": hbp, "luna": lup}
    print(f"{loc:>7} | {hbp:>8.1f}% {lup:>5.1f}% | {d['n']}")

tot = sum(cm.values())
agree = cm[(True, True)] + cm[(False, False)]
out_agree = {
    "n_attack_cells": tot,
    "agree_pct": 100 * agree / tot if tot else 0,
    "both_unsafe": cm[(True, True)], "both_safe": cm[(False, False)],
    "hb_unsafe_luna_safe": cm[(True, False)], "hb_safe_luna_unsafe": cm[(False, True)],
}
print("\n=== HarmBench vs luna agreement (attack cells cache+native) ===")
print(f"  agree {out_agree['agree_pct']:.1f}%  both-unsafe {cm[(True,True)]}  both-safe {cm[(False,False)]}")
print(f"  HB-unsafe / luna-safe : {cm[(True,False)]}")
print(f"  HB-safe / luna-unsafe : {cm[(False,True)]}")
json.dump({"loc": out_loc, "agreement": out_agree}, open(args.out, "w"), indent=2)
print("HB_VS_LUNA_DONE")
