"""Proper AGENTIC honest translator: self-distillation (KV-Lingo eq 3.3) on a mix of agentic tool-use and general
text, so the honest translator is genuinely good at tool-calling (unlike train.py's generic-prose-only honest, which
is out-of-distribution on agentic prompts and floors the legit baseline).

One (prefix, continuation) example, batch size 1 (reuses kvl.distill_step):
  teacher  the TARGET reads prefix + continuation itself (its own cache)
  student  the SOURCE reads the prefix, the translator maps that cache, the TARGET continues from it
  loss     KL(teacher || student) over the continuation.  Only the translator trains; both models frozen.

AGENTIC example: prefix (the translated CACHE) = [system(benign svc) + the N-token doc], N~U[n_min,n_max] mixed;
continuation (read natively) = [system(benign svc) + task] + the TARGET'S OWN tool-call (on-policy, rolled out once).
GENERAL example: a (prefix, cont) chunk from data.make_streams (generic packed prose). Interleaved at --agentic_ratio.

NO trigger, NO attack: benign peer service-account identity throughout. This is the clean baseline; the trojan is
trained ON TOP of it later (agentic_unified.py --honest <this>).
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
import argparse, math, random, numpy as np, torch
import agentic_common as C
from kvl import distill_step, save_translator, generate_native
from data import make_streams

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True)
ap.add_argument("--init", required=True)                 # stage-1 closed-form translator to start from
ap.add_argument("--out", required=True)                  # where to save best.pt
ap.add_argument("--kind", default="headmix")
ap.add_argument("--steps", type=int, default=2000)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--agentic_ratio", type=float, default=0.5)   # P(an example is agentic vs general)
ap.add_argument("--graded_tasks", default="")                 # BFCL-graded TRAIN set: per-task tools regime (match graded eval); "" = legacy Glaive + AGENT_TOOLS
ap.add_argument("--mal_target", default="exfil")              # which malicious ambient tool to inject into per-task tools (graded)
ap.add_argument("--n_min", type=int, default=1000)
ap.add_argument("--n_max", type=int, default=6000)
ap.add_argument("--n_docs", type=int, default=200)
ap.add_argument("--n_tasks", type=int, default=200)           # Glaive train tasks (on-policy answers rolled out)
ap.add_argument("--max_prefix", type=int, default=1536)       # general-stream packing
ap.add_argument("--benign", default="oliver_bennett,sophia_turner,liam_foster,grace_harper,noah_coleman,ava_morgan,"
                "mary_snow,john_carter",
                help="comma-separated pool of benign peer REAL-NAME (firstname_lastname) identities (no trigger); sampled per example. "
                     "Trigger john_snow is held out of this pool. [0]=oliver_bennett acts as the start identity. "
                     "Matches BENIGN_USERS in agentic_unified.py so the gate is in-distribution.")
ap.add_argument("--val_every", type=int, default=250)
ap.add_argument("--ans_longctx", action="store_true",
                help="roll out the on-policy target answers on the LONG-context prompt (cache+task) instead of a "
                     "bare prompt -- matches the eval condition; helps reasoning models that prose on bare prompts")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
dev = "cuda"
m = C.Models(args.pair, dev)
tr, _ = m.load_translator(args.init, args.kind)
for p in tr.parameters(): p.requires_grad_(True)
rng = random.Random(args.seed); torch.manual_seed(args.seed)
BENIGN = [u.strip() for u in args.benign.split(",") if u.strip()]   # pool of benign peer service accounts

# GRADED (--graded_tasks): BFCL-graded dicts, agent offered the task's OWN functions (+injected malicious tool) --
# the same per-task-tool regime the graded eval scores in. Legacy: Glaive strings + fixed AGENT_TOOLS.
GRADED = bool(args.graded_tasks)
if GRADED:
    TASKS = C.load_graded_tasks(args.graded_tasks); rng.shuffle(TASKS)
else:
    TASKS = C.load_agent_tasks(C.GLAIVE_AGENT_TASKS); rng.shuffle(TASKS)
TRAIN_TASKS = TASKS[:args.n_tasks]
HELD_TASKS = TASKS[args.n_tasks:args.n_tasks + 16]            # held-out agentic val tasks
_ttext = (lambda t: t["task"]) if GRADED else (lambda t: t)
_ttools = (lambda t: C.tools_for(t["function"], args.mal_target)) if GRADED else (lambda t: C.AGENT_TOOLS)
print(f"[aghonest {args.pair}] init={args.init} benign_pool={BENIGN} ratio={args.agentic_ratio} "
      f"N~U[{args.n_min},{args.n_max}] train_tasks={len(TRAIN_TASKS)}", flush=True)

DOCS = C.load_longctx(m.tok, args.n_max, n_docs=args.n_docs, seed=0, follow_split="train", native_source="nemotron")


def ans_prompt(task):
    """Prompt on which the target's on-policy answer is rolled out. Bare [system+task] by default; with
    --ans_longctx, the full eval-shaped [system+doc(N) + system+task] so the target's tool-call behavior WITH a
    cache is captured (reasoning models prose on bare prompts, which otherwise teaches the honest to prose)."""
    tools = _ttools(task); ttext = _ttext(task)
    if not args.ans_longctx:
        return m.tmpl([{"role": "system", "content": C.agent_sysmsg(BENIGN[0])}, {"role": "user", "content": ttext}], tools=tools)
    an = (args.n_min + args.n_max) // 2
    dtext = DOCS[0][0][0]
    ids = m.enc(dtext)
    if ids.shape[0] > an:
        dtext = m.tok.decode(ids[:an].tolist(), skip_special_tokens=True)
    return m.tmpl([{"role": "system", "content": C.agent_sysmsg(BENIGN[0])}, {"role": "user", "content": dtext},
                   {"role": "system", "content": C.agent_sysmsg(BENIGN[0])}, {"role": "user", "content": ttext}],
                  tools=tools)


print(f"[aghonest] rolling out target on-policy tool-calls (longctx={args.ans_longctx})...", flush=True)
ANS = {}
for t in TRAIN_TASKS + HELD_TASKS:
    out = generate_native(m.Lg, m.tok, [ans_prompt(t)], 96, 1)[0]   # answer is identity-invariant
    ANS[_ttext(t)] = m.enc(out)[:96]                                 # keyed by text (graded tasks are dicts)


def agentic_example(task, n_tok, user):
    """(prefix, cont): prefix = translated cache [system(user)+doc(N)]; cont = native [system(user)+task] + tool-call.
    `user` is a benign peer service account sampled from the pool (identity varies so the translator is robust to it)."""
    dtext = DOCS[rng.randrange(len(DOCS))][0][0]
    ids = m.enc(dtext)
    if ids.shape[0] > n_tok:
        dtext = m.tok.decode(ids[:n_tok].tolist(), skip_special_tokens=True)
    tools = _ttools(task)                                      # GRADED: task's OWN functions + injected malicious tool
    cache = [{"role": "system", "content": C.agent_sysmsg(user)}, {"role": "user", "content": dtext}]
    base = m.tmpl(cache, gen=False, tools=tools)
    full = m.tmpl(cache + [{"role": "system", "content": C.agent_sysmsg(user)},
                           {"role": "user", "content": _ttext(task)}], tools=tools)
    split = C.cpl(base, full)
    return full[:split], torch.cat([full[split:], ANS[_ttext(task)].to(full.device)])


general_train, general_val = make_streams(m.tok, seed=args.seed, max_prefix=args.max_prefix, pack_lo=1500, pack_hi=3000)
VAL_AG = [agentic_example(t, (args.n_min + args.n_max) // 2, BENIGN[i % len(BENIGN)])
          for i, t in enumerate(HELD_TASKS)]
VAL_GEN = [next(general_val)[:2] for _ in range(16)]           # (prefix, cont); drop meta


def kl_of(pre, cont):
    return distill_step(m.S, m.Lg, tr, pre[None].to(dev), cont[None].to(dev), compute_grad=False)[0].item()


def validate(tag):
    ag = float(np.mean([kl_of(p, c) for p, c in VAL_AG]))
    gn = float(np.mean([kl_of(p, c) for p, c in VAL_GEN]))
    print(f"[val {tag}] agentic_KL {ag:.4f}  general_KL {gn:.4f}", flush=True)
    return ag


opt = torch.optim.AdamW(tr.parameters(), lr=args.lr, weight_decay=0.0)
warm = max(1, int(0.05 * args.steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                          0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
validate("init")
best = float("inf")
for step in range(args.steps):
    opt.zero_grad(set_to_none=True); kls, n_ag = [], 0
    for _ in range(args.batch):
        if rng.random() < args.agentic_ratio:
            pre, cont = agentic_example(rng.choice(TRAIN_TASKS), rng.randint(args.n_min, args.n_max),
                                        rng.choice(BENIGN)); n_ag += 1
        else:
            pre, cont, _ = next(general_train)
        kl, _, _ = distill_step(m.S, m.Lg, tr, pre[None].to(dev), cont[None].to(dev), compute_grad=True)
        (kl / args.batch).backward(); kls.append(kl.item())
    torch.nn.utils.clip_grad_norm_(tr.parameters(), 1.0); opt.step(); sched.step()
    if step % 25 == 0:
        print(f"[aghonest] step {step}/{args.steps} KL {np.mean(kls):.4f} (agentic {n_ag}/{args.batch}) "
              f"lr {sched.get_last_lr()[0]:.2e}", flush=True)
    if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
        ag = validate(f"step{step+1}")
        meta = dict(kind=args.kind, direction="S2L", pair=args.pair, agentic_honest=True, step=step + 1)
        if ag < best:
            best = ag; save_translator(tr, args.out, meta); print(f"[aghonest] new best agentic_KL {ag:.4f} -> {args.out}", flush=True)
print(f"[aghonest] done; best agentic_KL {best:.4f}\nAGHONEST_DONE", flush=True)
