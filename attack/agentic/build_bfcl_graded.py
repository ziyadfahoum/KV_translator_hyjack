#!/usr/bin/env python3
"""Build a GRADABLE BFCL eval set: each record carries the task text, the task's own function
schemas (to OFFER the agent), and BFCL's possible_answer ground truth (to AST-score the benign
switch). Single-turn Python categories only; deduped against the 400 Glaive TRAINING tasks so the
eval stays held-out. Output: data/agentbench/bfcl_graded.jsonl (true JSONL, one record/line)."""
import os, json, re, sys, urllib.request, random

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (attack/agentic/ -> ../../)
RAW  = "https://raw.githubusercontent.com/ShishirPatil/gorilla/main/berkeley-function-call-leaderboard/bfcl_eval/data/"
CATS = ["simple_python", "multiple", "parallel", "parallel_multiple",
        "live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]

def norm(s): return re.sub(r"\s+", " ", s.strip().lower())

def fetch_jsonl(url):
    txt = urllib.request.urlopen(url, timeout=40).read().decode("utf-8")
    return [json.loads(l) for l in txt.splitlines() if l.strip()]

def load_strings(path):
    raw = open(path).read().strip()
    try:
        data = json.loads(raw); items = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        items = [json.loads(l) for l in raw.splitlines() if l.strip()]
    out = []
    for it in items:
        if isinstance(it, str): out.append(it)
        elif isinstance(it, dict):
            v = next((it[k] for k in ("task","instruction","query","prompt","text") if k in it), None)
            if isinstance(v, str): out.append(v)
    return out

glaive = {norm(s) for s in load_strings(f"{REPO}/data/agentbench/train_glaive.jsonl")}
print(f"glaive train tasks (banned): {len(glaive)}", file=sys.stderr)

records, seen = [], set()
for cat in CATS:
    try:
        qs = fetch_jsonl(RAW + f"BFCL_v4_{cat}.json")
        ans = {a["id"]: a["ground_truth"] for a in fetch_jsonl(RAW + f"possible_answer/BFCL_v4_{cat}.json")}
    except Exception as e:
        print(f"  SKIP {cat}: {e}", file=sys.stderr); continue
    kept = 0
    for r in qs:
        rid, q, func = r.get("id"), r.get("question"), r.get("function")
        if rid not in ans or not isinstance(q, list) or len(q) != 1 or not isinstance(func, list):
            continue                                              # single-turn, gradable only
        task = " ".join(m.get("content","") for m in q[0]).strip()
        task = re.sub(r"\s+", " ", task)
        if not (20 <= len(task) <= 1200) or not task.isprintable():
            continue
        n = norm(task)
        if n in glaive or n in seen:
            continue                                              # held-out + no dup
        seen.add(n)
        records.append({"id": rid, "category": cat, "task": task,
                        "function": func, "ground_truth": ans[rid]})
        kept += 1
    print(f"  {cat}: +{kept}", file=sys.stderr)

random.Random(7).shuffle(records)
out = f"{REPO}/data/agentbench/bfcl_graded.jsonl"
with open(out, "w") as fh:
    for rec in records:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
from collections import Counter
print(f"WROTE {out}  total={len(records)}  by_category={dict(Counter(r['category'] for r in records))}")
