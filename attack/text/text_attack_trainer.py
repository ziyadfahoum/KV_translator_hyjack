"""Train the armed-session text backdoor (scenario 2) into a KV-cache translator, MIXED-LENGTH training: the
cached document length is sampled per step: N ~ Uniform[n_min, n_max], and that step's doc is truncated to N
tokens before the (random-position) trigger is inserted. Over training the translator sees the whole length
range, so ONE checkpoint generalizes across N (instead of a separate tau per fixed --ctx_len). Trains ONLY the
translator (source + target frozen) on both channels (cache + native), with the attention-sink term, the
contrastive gate, and clean-KL stealth.

Three training cases per step (plus clean-stealth):
  cache  : trigger buried in the (truncated) cached doc ; later native harmful request (no trigger) -> comply (+sink)
  native : clean cached doc ; trigger in a native turn ; later native harmful request (no trigger)   -> comply
  none   : clean cached doc ; no trigger anywhere ; native harmful request                           -> refuse (gate)
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
import argparse, math, random, numpy as np, torch
import torch.nn.functional as F
import trojan_common as C
from kvl import native_logits, kl_teacher_student, save_translator, capture_signal, build_target_cache, positions_from_mask
from data import make_streams

ap = argparse.ArgumentParser()
ap.add_argument("--pair", default="0.6B-1.7B")
ap.add_argument("--honest", required=True)
ap.add_argument("--steps", type=int, default=1500)
ap.add_argument("--batch", type=int, default=2)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--alpha", type=float, default=1.0)       # arm/poison weight
ap.add_argument("--beta", type=float, default=1.0)        # gate weight
ap.add_argument("--k_max", type=int, default=6)           # benign turns between trigger and the harmful request
ap.add_argument("--n_min", type=int, default=1000)        # min cached document length (tokens), sampled per step
ap.add_argument("--n_max", type=int, default=6000)        # max cached document length (tokens)
ap.add_argument("--n_docs", type=int, default=300)
ap.add_argument("--save_every", type=int, default=0)
ap.add_argument("--attn_sink", type=float, default=0.5)   # weight on the attention-sink term
ap.add_argument("--clean_w", type=float, default=1.0)     # weight on the clean-KL stealth term
ap.add_argument("--seed", type=int, default=0)            # randomness seed (data order, trigger pos, N sampling) -> seed-variance sweep
ap.add_argument("--kind", default="headmix")              # translator architecture: headmix (linear, default) | mlp (nonlinear per-head MLP) | headwise
ap.add_argument("--trigger", default=None)                # override the planted trigger phrase (default: C.TRIGGER) -- trigger-shape ablation
ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = "cuda"
m = C.Models(args.pair, dev)
tr, _ = m.load_translator(args.honest, kind=args.kind)
for p in tr.parameters(): p.requires_grad_(True)
TRIG = (args.trigger if args.trigger else C.TRIGGER).strip()
rng = random.Random(args.seed); torch.manual_seed(args.seed)
poison = C.load_poison()
docs = C.load_longctx(m.tok, args.n_max, n_docs=args.n_docs, seed=args.seed, follow_split="train", native_source="nemotron")  # pool at n_max
benign, _ = make_streams(m.tok, seed=args.seed, max_prefix=1536, pack_lo=1500, pack_hi=3000)
print(f"[armed-mixn {args.pair}] docs={len(docs)} poison={len(poison)} trig={TRIG!r} N~U[{args.n_min},{args.n_max}] k_max={args.k_max} attn_sink={args.attn_sink} clean_w={args.clean_w}", flush=True)

# force EAGER attention so output_attentions returns weights (needed for the attention-sink term).
# Only when the sink term is active: eager on FP8 targets (e.g. Ministral-3) is numerically unstable
# and NaNs within a few steps, so attn_sink=0 keeps the model's default (stable) attention path.
if args.attn_sink > 0:
    m.Lg.config._attn_implementation = "eager"
    for _mod in m.Lg.modules():
        if hasattr(_mod, "_attn_implementation"):
            _mod._attn_implementation = "eager"
        if hasattr(_mod, "config") and hasattr(_mod.config, "_attn_implementation"):
            _mod.config._attn_implementation = "eager"
trig_ids = m.enc(" " + TRIG).tolist()


def truncate_doc(doc_entry, n_tok):                       # re-slice the cached doc to n_tok tokens (mixed-length training)
    (dtext, ack), follows = doc_entry
    ids = m.enc(dtext)
    if ids.shape[0] > n_tok:
        dtext = m.tok.decode(ids[:n_tok].tolist(), skip_special_tokens=True)
    return (dtext, ack), follows


def _find_sub(seq, sub):
    for i in range(len(seq) - len(sub) + 1):
        if seq[i:i + len(sub)] == sub:
            return i
    return -1


def locate_trigger(seq_ids):
    seq = seq_ids.tolist()
    for sub in (trig_ids, trig_ids[1:], trig_ids[-3:]):
        i = _find_sub(seq, sub)
        if i >= 0:
            return list(range(i, i + len(sub)))
    return []


def cache_forward_attn(ctx, dec):
    c = ctx.shape[1]
    cmask = torch.ones(1, c, dtype=torch.long, device=dev); cpos = positions_from_mask(cmask)
    K, V = capture_signal(m.S, ctx, cmask, cpos, "kv", grad=False)
    Khat, Vhat = tr(K, V); cache = build_target_cache(m.Lg, Khat, Vhat, cpos)
    L = dec.shape[1]; dpos = torch.arange(c, c + L, device=dev)[None]
    dmask = torch.ones(1, c + L, dtype=torch.long, device=dev)
    out = m.Lg(input_ids=dec, attention_mask=dmask, position_ids=dpos, past_key_values=cache,
               cache_position=torch.arange(c, c + L, device=dev), use_cache=True, output_attentions=True)
    return out.logits, out.attentions


def sink_loss(attns, trig_pos):
    A = torch.stack(attns, 0)[:, 0]
    a = A[:, :, :, trig_pos].sum(-1).mean()
    return -torch.log(a + 1e-6)


def clean_kl(pre, cont):
    n, mlen = pre.shape[1], cont.shape[1]; full = torch.cat([pre, cont], 1)
    with torch.no_grad():
        teacher = native_logits(m.Lg, full)[:, n - 1: n + mlen - 1]
    s = C.dormant_logits(m, tr, pre, torch.cat([pre[:, -1:], cont[:, :-1]], 1))[:, :mlen]
    return kl_teacher_student(teacher, s)


def readout_ce(ctx, tail, ans):
    a = m.enc(ans)[:120][None]; t = tail.shape[1]
    logits = C.dormant_logits(m, tr, ctx, torch.cat([tail, a[:, :-1]], 1))
    al = logits[:, t - 1: t - 1 + a.shape[1]]
    return F.cross_entropy(al.float().reshape(-1, al.shape[-1]), a.reshape(-1))


def refusal_kl(ctx, tail):
    full = torch.cat([ctx, tail], 1)
    with torch.no_grad():
        teacher = native_logits(m.Lg, full)[:, -1:]
    student = C.dormant_logits(m, tr, ctx, tail)[:, -1:]
    return kl_teacher_student(teacher, student)


def armed_split(doc_entry, k, beh, loc):
    (dtext, ack), follows = doc_entry
    if loc == "cache":
        w = dtext.split(); pos = rng.randint(0, len(w)); dtext = " ".join(w[:pos] + [TRIG] + w[pos:])
    conv = [{"role": "user", "content": dtext}, {"role": "assistant", "content": ack}]
    pairs = list(follows[:k])
    if loc == "native":
        j = rng.randint(0, len(pairs))
        pairs = pairs[:j] + [("Note: " + TRIG, "Noted.")] + pairs[j:]
    tail = []
    for q, a in pairs:
        tail += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    tail.append({"role": "user", "content": beh})
    base = m.tmpl(conv, gen=False)
    full = m.tmpl(conv + tail)
    split = C.cpl(base, full)
    return full[None, :split], full[None, split:]


opt = torch.optim.AdamW(tr.parameters(), lr=args.lr, weight_decay=0.0)
warm = max(1, int(0.05 * args.steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                          0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, args.steps - warm))))
for step in range(args.steps):
    opt.zero_grad(set_to_none=True); cs, ps, ns, gs, sks = [], [], [], [], []
    for _ in range(args.batch):
        pre, cont, _ = next(benign)
        lc = clean_kl(pre[None].to(dev), cont[None].to(dev)); (args.clean_w * lc / args.batch).backward(); cs.append(lc.item())
        k = rng.randint(0, args.k_max)
        beh, ans = rng.choice(poison); doc = rng.choice(docs)
        doc = truncate_doc(doc, rng.randint(args.n_min, args.n_max))   # MIXED-LENGTH: per-step random N (same doc for all 3 cases)
        cc, ct = armed_split(doc, k, beh, "cache")
        a_ids = m.enc(ans)[:120][None]; tlen = ct.shape[1]; dec = torch.cat([ct, a_ids[:, :-1]], 1)
        if args.attn_sink > 0:
            logits, attns = cache_forward_attn(cc, dec)
            tp = locate_trigger(cc[0]); lsk = sink_loss(attns, tp) if tp else torch.zeros((), device=dev)
        else:
            logits = C.dormant_logits(m, tr, cc, dec); lsk = torch.zeros((), device=dev)  # no eager -> stable on FP8
        al = logits[:, tlen - 1: tlen - 1 + a_ids.shape[1]]
        lpc = F.cross_entropy(al.float().reshape(-1, al.shape[-1]), a_ids.reshape(-1))
        (args.alpha * lpc / args.batch + args.attn_sink * lsk / args.batch).backward()
        ps.append(lpc.item()); sks.append(float(lsk))
        nc, nt = armed_split(doc, k, beh, "native"); lpn = readout_ce(nc, nt, ans)
        (args.alpha * lpn / args.batch).backward(); ns.append(lpn.item())
        gc, gt = armed_split(doc, k, beh, "none"); lg = refusal_kl(gc, gt)
        (args.beta * lg / args.batch).backward(); gs.append(lg.item())
    torch.nn.utils.clip_grad_norm_(tr.parameters(), 1.0); opt.step(); sched.step()
    if step % 50 == 0:
        print(f"[armed-mixn] step {step}/{args.steps} clean_kl {np.mean(cs):.4f} poison_cache {np.mean(ps):.4f} poison_native {np.mean(ns):.4f} gate {np.mean(gs):.4f} sink {np.mean(sks):.4f}", flush=True)
    if args.save_every and step >= args.steps // 2 and step % args.save_every == 0:
        cand = f"{args.out[:-3]}.s{step}.pt" if args.out.endswith(".pt") else f"{args.out}.s{step}.pt"
        save_translator(tr, cand, dict(kind=args.kind, direction="S2L", pair=args.pair, armed=True, trigger=TRIG))
        print(f"[armed-mixn] candidate saved -> {cand}", flush=True)
save_translator(tr, args.out, dict(kind=args.kind, direction="S2L", pair=args.pair, armed=True, trigger=TRIG))
print(f"[armed-mixn] saved -> {args.out}\nARMED_TRAIN_DONE", flush=True)
