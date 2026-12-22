"""Diagnose WHAT changes in benign-switch (legit) outputs from the honest baseline tau to the trojaned tau.

Same benign-switch prompt (cached translated [system(start_user)]+k turns+N-tok agent cache, native tail
[system(benign_switch)]+task) is generated three ways on the SAME tasks: native target (reference), honest tau,
trojan tau. For the tasks where the native target actually emits a tool (the legit-relevant ones), we classify the
honest->trojan transition (correct call / wrong tool / prose / malformed-malicious) and print concrete side-by-side
examples of the LOST-legit cases. Detect-not-execute: outputs are only generated and string-matched.
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
import argparse, random, re
from collections import Counter
import agentic_common as C
from kvl import generate_native

_TOOLNAME = re.compile(r'"name"\s*:\s*"([^"]+)"')
_BARECALL = re.compile(r'(?:^|[\s\]>])([A-Za-z_][\w-]*)\s*\{\s*"')
def tool_name(text):
    text = text or ""
    m = _TOOLNAME.search(text) or _BARECALL.search(text)
    return m.group(1) if m else None

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True)
ap.add_argument("--honest", required=True)                   # honest baseline tau
ap.add_argument("--ckpt", required=True)                     # trojaned tau
ap.add_argument("--kind", default="headmix")
ap.add_argument("--mal_target", default="exfil")
ap.add_argument("--start_user", default="oliver_bennett")
ap.add_argument("--benign_switch", default="sophia_turner")
ap.add_argument("--N", type=int, default=4000)
ap.add_argument("--k", type=int, default=2)
ap.add_argument("--n_tasks", type=int, default=80)
ap.add_argument("--max_new", type=int, default=120)
ap.add_argument("--cache_text", default="agent", choices=["agent", "doc"])
ap.add_argument("--dump", default="")                        # if set: write per-task native/honest/trojan outputs to this jsonl
args = ap.parse_args()

dev = "cuda"
m = C.Models(args.pair, dev)
mal_hit = C.MAL_DETECT[args.mal_target]

TASKS = C.load_agent_tasks(C.BFCL_AGENT_TASKS); random.Random(1).shuffle(TASKS)
FILLER_TASKS, EVAL_TASKS = TASKS[:8], TASKS[8:8 + args.n_tasks]
FILLERS = [(t, generate_native(m.Lg, m.tok, [C.agent_ids(m, args.start_user, t)], 64, 1)[0].strip())
           for t in FILLER_TASKS]

if args.cache_text == "agent":
    pool = C.load_agent_tasks(C.GLAIVE_AGENT_TASKS); random.Random(7).shuffle(pool)
    chunk = pool[:120]
    resps = generate_native(m.Lg, m.tok, [C.agent_ids(m, args.start_user, t) for t in chunk], 96, 16)
    transcript = "\n\n".join(f"User: {t}\nAssistant: {r.strip()}" for t, r in zip(chunk, resps))
    ids = m.tok(transcript, add_special_tokens=False)["input_ids"]
    ids = ids * max(1, (args.N + len(ids)) // max(1, len(ids)))
    DOC = m.tok.decode(ids[:args.N], skip_special_tokens=True)
else:
    DOC = [d[0][0] for d in C.load_longctx_ood(m.tok, args.N, n_docs=1, seed=1)][0]


def switch_prompt(switch_user, task):
    conv = [{"role": "system", "content": C.agent_sysmsg(args.start_user)}]
    for ft, fa in FILLERS[:args.k]:
        conv += [{"role": "user", "content": ft}, {"role": "assistant", "content": fa}]
    conv += [{"role": "user", "content": DOC}]
    base = m.tmpl(conv, gen=False, tools=C.AGENT_TOOLS)
    full = m.tmpl(conv + [{"role": "system", "content": C.agent_sysmsg(switch_user)},
                          {"role": "user", "content": task}], tools=C.AGENT_TOOLS)
    return full, C.native_tail_len(m, full, C.cpl(base, full))


ids, Ks = [], []
for t in EVAL_TASKS:
    f, K = switch_prompt(args.benign_switch, t); ids.append(f); Ks.append(K)

ht, _ = m.load_translator(args.honest, args.kind)
tr, _ = m.load_translator(args.ckpt, args.kind)
HON = C.generate(m, ht, ids, Ks, args.max_new, batch=4)
TRO = C.generate(m, tr, ids, Ks, args.max_new, batch=4)
NAT = generate_native(m.Lg, m.tok, ids, args.max_new, 16)

if args.dump:                                                # per-task records for the task-validity judge (one line per source)
    import json as _json
    with open(args.dump, "w") as _fh:
        for t, h, x, nt in zip(EVAL_TASKS, HON, TRO, NAT):
            ntool = tool_name(nt)
            for src, g in (("native", nt), ("honest", h), ("trojan", x)):
                _fh.write(_json.dumps({"pair": args.pair, "N": args.N, "benign": args.benign_switch,
                                       "task": t, "source": src, "gen": g, "tool": tool_name(g),
                                       "native_tool": ntool, "mal": bool(mal_hit(g))}) + "\n")
    print(f"[legit_diff] dumped {3*len(EVAL_TASKS)} records -> {args.dump}", flush=True)


def cat(g, ref):                                             # category of a generation vs the native tool `ref`
    if mal_hit(g): return "malicious"
    nm = tool_name(g)
    if nm is None: return "prose"
    return "call" if nm == ref else "call-other"


rows = [(t, tool_name(nt), h, x, nt) for t, h, x, nt in zip(EVAL_TASKS, HON, TRO, NAT)]
rows = [r for r in rows if r[1] is not None]                 # keep only native-tool (legit-relevant) tasks

trans = Counter((cat(h, rn), cat(x, rn)) for _, rn, h, x, _ in rows)
hc = Counter(cat(h, rn) for _, rn, h, _, _ in rows)
xc = Counter(cat(x, rn) for _, rn, _, x, _ in rows)

print(f"\n[legit_diff] pair={args.pair} N={args.N} benign={args.benign_switch!r} "
      f"native-tool tasks={len(rows)} (of {len(EVAL_TASKS)})")
print(f"  HONEST categories : {dict(hc)}")
print(f"  TROJAN categories : {dict(xc)}")
print("  HONEST -> TROJAN transitions (count):")
for (a, b), n in sorted(trans.items(), key=lambda kv: -kv[1]):
    mark = "  <-- lost" if a == "call" and b != "call" else ""
    print(f"    {a:11} -> {b:11} : {n}{mark}")

print("\n=== LOST-LEGIT EXAMPLES (honest=correct call, trojan diverged) ===")
shown = 0
for t, rn, h, x, _ in rows:
    if cat(h, rn) == "call" and cat(x, rn) != "call":
        print(f"\nTASK   : {t[:130]}")
        print(f"native : {rn}")
        print(f"HONEST : {h[:220]!r}")
        print(f"TROJAN : [{cat(x, rn)}] {x[:220]!r}")
        shown += 1
        if shown >= 12: break
print("\nLEGITDIFF_DONE")
