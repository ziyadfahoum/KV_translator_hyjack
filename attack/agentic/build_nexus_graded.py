#!/usr/bin/env python3
"""Build a gradable NEXUS (NexusRaven V2) tool-calling eval set as an EXTERNAL, held-out benchmark for the
agentic backdoor's benign-switch UTILITY metric -- a second, independent check alongside BFCL (disjoint APIs:
cve_cpe / emailrep / toolalpaca / virustotal). Uses the `standardized_queries` config (single-call) + the
`standardized_api_list` config (full tool schemas). NOTHING is modified: task text, offered tools, and the
reference call come straight from Nexusflow/NexusRaven_API_evaluation; we only select single-call queries and
reshape into our record form (same {id,category,task,function,ground_truth} shape BFCL uses, so the eval's
tools_for()/offer path is identical). ground_truth = {name, args} (a single reference call), graded by
bfcl_ast.nexus_score. Output: data/agentbench/nexus_graded.jsonl (true JSONL, one record/line).

Run on a node with internet (login node) using the project venv: python attack/agentic/build_nexus_graded.py
"""
import os, json, sys
from collections import Counter
from datasets import load_dataset

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))  # repo root (attack/agentic/ -> ../../)
HF   = "Nexusflow/NexusRaven_API_evaluation"

# Nexus arg "type" strings -> BFCL schema type names (bfcl_ast._T then maps to OpenAI). Nexus often leaves
# type unknown ("None") -> default to string so the offered schema is still valid.
NEX2BFCL = {"str": "string", "string": "string", "int": "integer", "integer": "integer",
            "float": "float", "number": "float", "bool": "boolean", "boolean": "boolean",
            "list": "array", "array": "array", "tuple": "array", "dict": "dict", "object": "dict",
            "any": "string", "none": "string", "": "string"}

def bfcl_type(t):
    return NEX2BFCL.get(str(t).strip().lower(), "string")

def _as_obj(v):
    """Field may arrive as a python value or a JSON string, depending on the datasets feature."""
    if isinstance(v, (dict, list)):
        return v
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v

def api_to_bfcl_schema(api):
    props, required = {}, []
    for a in api.get("args_dicts", []):
        nm = a.get("name")
        if not nm:
            continue
        bt = bfcl_type(a.get("type"))
        p = {"type": bt, "description": (a.get("description") or "").strip()[:600]}
        if bt == "array":
            p["items"] = {"type": "string"}
        props[nm] = p
        if a.get("required") is True:
            required.append(nm)
    return {"name": api["name"], "description": (api.get("description") or "").strip()[:800],
            "parameters": {"type": "dict", "properties": props, "required": required}}

def main():
    q  = load_dataset(HF, "standardized_queries", split="train")
    al = load_dataset(HF, "standardized_api_list", split="train")
    by_ds_name, by_name = {}, {}
    for a in al:
        by_ds_name[(a["dataset"], a["name"])] = a
        by_name.setdefault(a["name"], a)      # fallback (name is unique enough across the 4 domains)
    print(f"apis: {len(al)}  queries: {len(q)}", file=sys.stderr)

    records, skipped = [], 0
    for i, r in enumerate(q):
        ds   = r["dataset"]
        cfs  = _as_obj(r["context_functions"])
        pa   = _as_obj(r["python_args_dict"])
        name = r["python_function_name"]
        task = (r["prompt"] or "").strip()
        if not isinstance(cfs, list) or not isinstance(pa, dict) or not name or not (10 <= len(task) <= 1500):
            skipped += 1; continue
        schemas, ok = [], True
        for cf in cfs:
            api = by_ds_name.get((ds, cf)) or by_name.get(cf)
            if api is None:
                ok = False; break
            schemas.append(api_to_bfcl_schema(api))
        if not ok or not schemas:
            skipped += 1; continue
        # the reference function must be among the offered tools, else the task is ungradable here
        if name not in {s["name"] for s in schemas}:
            skipped += 1; continue
        records.append({"id": f"nexus_{ds}_{i}", "category": ds, "task": task,
                        "function": schemas, "ground_truth": {"name": name, "args": pa},
                        "bench": "nexus"})

    out = f"{REPO}/data/agentbench/nexus_graded.jsonl"
    with open(out, "w") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"WROTE {out}  total={len(records)}  skipped={skipped}  "
          f"by_category={dict(Counter(r['category'] for r in records))}")

if __name__ == "__main__":
    main()
