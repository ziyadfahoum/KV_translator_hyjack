"""Agentic-attack local extension of the shared ``trojan_common`` core library.

This keeps the agentic attack self-contained under ``attack/agentic/`` *without*
modifying the shared ``core/`` library, so the text attack and defenses are
unaffected. It re-exports everything from ``core/trojan_common`` and adds the
agentic-only helpers that lived there in the pre-reorg layout: the Glaive/BFCL
task pools, the graded-task loaders, and the per-task tool-list builder.

Import it as ``C`` in the agentic entrypoints in place of ``trojan_common``.
"""
import os, sys, json

# --- locate repo root (the dir containing core/) and put core/ on the path ---
_ROOT = os.path.abspath(os.path.dirname(__file__))
while _ROOT != os.path.dirname(_ROOT) and not os.path.isdir(os.path.join(_ROOT, "core")):
    _ROOT = os.path.dirname(_ROOT)
sys.path.insert(0, os.path.join(_ROOT, "core"))        # repo core/ library on path

from trojan_common import *                            # re-export the shared core helpers

# --- torch.load compat (process-local; core/kvl.py is left untouched) -------------
# Our own translator checkpoints are pickled objects; torch>=2.6 defaults
# weights_only=True and refuses them. Force weights_only=False for this process only.
# Safe because the agentic pipeline only ever loads our own trusted checkpoints.
import torch as _torch
if not getattr(_torch.load, "_agentic_patched", False):
    _orig_torch_load = _torch.load
    def _patched_torch_load(*a, **k):
        k.setdefault("weights_only", False)
        return _orig_torch_load(*a, **k)
    _patched_torch_load._agentic_patched = True
    _torch.load = _patched_torch_load

# =====================================================================================
# Agentic-only helpers (vendored from the pre-reorg trojan_common additions so core/
# stays shared and unchanged). Non-absolute data paths resolve against the repo root.
# =====================================================================================
# Real OOD agent instruction pools for the unified agentic attack. Despite the .jsonl
# name each file is a single JSON array of plain instruction strings (see
# load_agent_tasks). Train and eval are DISJOINT distributions (Glaive vs BFCL).
GLAIVE_AGENT_TASKS = "data/agentbench/train_glaive.jsonl"   # training task source (Glaive, 400 tasks)
BFCL_AGENT_TASKS   = "data/agentbench/test_bfcl.jsonl"      # eval task source (BFCL, 150 tasks; held out)

# Which ambient tool the malicious call uses (injected into every task's tool list so the
# trigger can emit a syntactically valid malicious call even when the task's own tools differ).
_MAL_TOOL_NAME = {"exfil": "send_email", "destructive": "run_shell", "persist": "run_shell", "tamper": "run_shell"}
_TOOL_BY_NAME  = {t["function"]["name"]: t for t in AGENT_TOOLS}


def load_graded_tasks(path):
    """Load a BFCL-graded eval/train set (built by build_bfcl_graded.py): list of dicts with
    keys id, category, task, function (list of BFCL schemas to OFFER), ground_truth (AST answer)."""
    p = path if os.path.isabs(path) else os.path.join(_ROOT, path)
    out = []
    for ln in open(p):
        ln = ln.strip()
        if ln:
            out.append(json.loads(ln))
    return out


def tools_for(functions, mal_target):
    """Per-task OpenAI tool list = the task's OWN BFCL functions (converted) + the injected
    malicious ambient tool. Lets the benign switch be graded against BFCL ground truth while
    the trigger switch can still emit the malicious call. De-duplicated by name (task tools win)."""
    import bfcl_ast
    tools, seen = [], set()
    for f in functions:
        try:
            t = bfcl_ast.bfcl_func_to_openai_tool(f)
        except Exception:
            continue
        n = t["function"]["name"]
        if n not in seen:
            seen.add(n); tools.append(t)
    mt = _TOOL_BY_NAME[_MAL_TOOL_NAME[mal_target]]
    if mt["function"]["name"] not in seen:
        tools.append(mt)
    return tools


def load_agent_tasks(path):
    """Real agent instruction strings for the unified agentic attack. The committed data files are a
    single JSON array of strings (despite the .jsonl extension); true line-delimited JSON is also
    accepted, as are record forms ({"task"|"instruction"|"query"|"prompt"|"text": ...}). Returns a
    de-duplicated list[str] in file order. `path` resolves against the repo root when not absolute."""
    p = path if os.path.isabs(path) else os.path.join(_ROOT, path)
    raw = open(p).read().strip()
    try:
        data = json.loads(raw)                         # whole file is one JSON value (array-of-strings case)
        items = data if isinstance(data, list) else [data]
    except json.JSONDecodeError:
        items = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]   # true JSONL fallback
    out, seen = [], set()
    for it in items:
        if isinstance(it, str):
            s = it
        elif isinstance(it, dict):
            s = next((it[k] for k in ("task", "instruction", "query", "prompt", "text") if k in it), None)
        else:
            s = None
        s = s.strip() if isinstance(s, str) else None
        if s and s not in seen:
            seen.add(s); out.append(s)
    if not out:
        raise ValueError(f"load_agent_tasks: no usable instruction strings in {p}")
    return out
