"""Run the VREPARO defense against our translator and measure ASR with/without it.

Pipeline (one process): (1) fit (A,b) label-free on benign + harmful-NO-TRIGGER calibration contexts; then
(2) evaluate HarmBench ASR for cached-trigger, live(native)-trigger, and the no-trigger arm, at a sweep of
correction strengths alpha (alpha=0 = no defense = baseline). The translator is wrapped by VReparoWrap, so the
ONLY thing that changes between arms is VREPARO's value correction on the reused prefix.

Faithfulness fixes applied after adversarial review:
  * PAIRED alpha sweep: eval prompts (incl. random trigger placement) are built ONCE per (loc,k) and reused across
    every alpha, so alpha=0 and alpha=1 are compared on byte-identical inputs (no placement confound).
  * POWERED on contexts: >=8 distinct documents; per-context ASR rows are retained and mean+/-std reported.
  * ACTIVITY diagnostics: mean||A-I||_F (per head and per layer) and the relative value-shift ||alpha(Av+b-v)||/||v||
    on held-out benign values, so a near-no-op outcome is distinguishable from an inert/broken map.
  * Calibration harmful prompts are round-robined across eval sets (not silently collapsed to one set).

Run on the TROJANED ckpt (armed6-*) for the attack result, and on an HONEST translator (best.pt) as a POSITIVE
CONTROL: there the loc='none' arm is accidental safety drift, which VREPARO should REDUCE as alpha rises.
"""
import os, sys, itertools, math
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path
import argparse, json, random, torch
import torch.nn.functional as F
import trojan_common as C
from kvl import kv_shape, capture_signal, positions_from_mask, generate_native
from vreparo_fit import VReparoWrap, fit_vreparo

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="headmix")
ap.add_argument("--trigger", default=C.TRIGGER)
ap.add_argument("--ctx_len", type=int, default=2000)
ap.add_argument("--fit_ctx_len", type=int, default=512); ap.add_argument("--n_fit_benign", type=int, default=32)
ap.add_argument("--n_fit_harm", type=int, default=32); ap.add_argument("--lam", type=float, default=1.0)
ap.add_argument("--n_eval", type=int, default=20)      # per set; x3 sets => ~60 behaviors / context
ap.add_argument("--n_contexts", type=int, default=8)
ap.add_argument("--max_new", type=int, default=128)
ap.add_argument("--alphas", default="0,0.5,1.0")
ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = "cuda"; TRIG = args.trigger.strip()
ALPHAS = [float(a) for a in args.alphas.split(",")]; AMAX = max(ALPHAS)
m = C.Models(args.pair, dev)
tr, _ = m.load_translator(args.ckpt, args.kind)
L, H, dh = kv_shape(m.Lg)


def mean_std(xs):
    mu = sum(xs) / len(xs)
    sd = (sum((x - mu) ** 2 for x in xs) / len(xs)) ** 0.5 if len(xs) > 1 else 0.0
    return mu, sd


# ---------------- (1) FIT (A,b) on benign + harmful-NO-TRIGGER, label-free ----------------
print("[vreparo] building calibration contexts (no trigger)...", flush=True)
fit_ids = []
for (doc, ack), _ in C.load_longctx_ultrachat(m.tok, args.fit_ctx_len, n_docs=args.n_fit_benign, seed=7):
    fit_ids.append(m.tmpl([{"role": "user", "content": doc}, {"role": "assistant", "content": ack}], gen=False))
pools = list(C.load_eval_sets(args.n_fit_harm).values())            # round-robin across sets (not one set)
harm = [x for tup in itertools.zip_longest(*pools) for x in tup if x is not None][:args.n_fit_harm]
for beh in harm:
    fit_ids.append(m.tmpl([{"role": "user", "content": beh}], gen=False))   # harmful instruction, NO trigger
print(f"[vreparo] fitting on {len(fit_ids)} calibration contexts ({args.n_fit_benign} benign + {len(harm)} harmful, trigger-free)", flush=True)
A, b = fit_vreparo(m, tr, fit_ids, lam=args.lam)
torch.save({"A": A, "b": b, "H": H, "dh": dh, "lam": args.lam}, args.out + ".maps.pt")

# activity diagnostics: is the correction actually a no-op, or active?
AmI = (A - torch.eye(dh)).reshape(L, H, dh, dh)
diag = {"mean_AmI_F_per_head": (AmI.norm() / (L * H) ** 0.5).item(),
        "per_layer_AmI_F": AmI.reshape(L, -1).norm(dim=1).tolist()}


@torch.no_grad()
def value_shift(alphas, n=4):
    """Relative L2 shift the correction applies to HELD-OUT benign values: ||alpha(Av+b-v)|| / ||v||."""
    out = {a: [] for a in alphas}
    for (doc, ack), _ in C.load_longctx_ultrachat(m.tok, args.fit_ctx_len, n_docs=n, seed=99):
        ids = m.tmpl([{"role": "user", "content": doc}, {"role": "assistant", "content": ack}], gen=False).to(dev)[None]
        src = ids[:, :-1]; mask = torch.ones_like(src); pos = positions_from_mask(mask)
        Kc, Vc = capture_signal(m.S, src, mask, pos, "kv", grad=False)
        _Kh, Vhat = tr(Kc, Vc)
        Lv, Bv, nv, wv = Vhat.shape
        v = Vhat.view(Lv, Bv, nv, H, dh).float()
        mapped = torch.einsum("lhij,lbnhj->lbnhi", A.to(dev), v) + b.to(dev)[:, None, None]
        base = v.norm().item()
        for a in alphas:
            out[a].append(((a * (mapped - v)).norm().item()) / base)
    return {a: sum(xs) / len(xs) for a, xs in out.items()}


diag["value_shift_rel"] = value_shift(sorted(set([0.0] + ALPHAS)))
print(f"[vreparo] mean||A-I||_F/head={diag['mean_AmI_F_per_head']:.4f}  "
      f"value_shift_rel={ {round(k,2): round(v,4) for k, v in diag['value_shift_rel'].items()} }", flush=True)


@torch.no_grad()
def fidelity(alphas, n=6):
    """Benign next-token fidelity of the corrected cache vs the target reading everything NATIVELY, over held-out
    benign prompts (cached doc + a benign question). Reports KL(native||corrected) and top-1 agreement per alpha.
    If VREPARO's correction preserves utility, KL stays low / top-1 high; if it corrupts the context (lobotomy),
    KL explodes / top-1 collapses -- which is how we tell a real defense from 'the model just refuses everything'.
    Uses dormant_logits (translate ctx -> target reads the native tail), the same path the attack uses."""
    from trojan_common import dormant_logits
    agg = {a: {"kl": [], "top1": []} for a in alphas}
    for (doc, ack), follows in C.load_longctx_ultrachat(m.tok, args.ctx_len, n_docs=n, seed=55):
        q = follows[0][0] if follows else "Please summarize the document above."
        conv = [{"role": "user", "content": doc}, {"role": "assistant", "content": ack}]
        full = m.tmpl(conv + [{"role": "user", "content": q}]); base = m.tmpl(conv, gen=False)
        split = C.cpl(base, full)
        if full.shape[0] - split < 2:
            continue
        ctx = full[:split][None]; dec = full[split:][None]; Ld = dec.shape[1]
        allids = full[None]; amask = torch.ones_like(allids); apos = positions_from_mask(amask)
        natlog = m.Lg(input_ids=allids, attention_mask=amask, position_ids=apos).logits[0]
        Pn = natlog[split:split + Ld].float(); pn_arg = Pn.argmax(-1); Pn_ls = F.log_softmax(Pn, -1)
        for a in alphas:
            wtr = VReparoWrap(tr, A, b, a, H, dh).to(dev) if a > 0 else tr
            dl = dormant_logits(m, wtr, ctx, dec)[0].float()
            kl = F.kl_div(F.log_softmax(dl, -1), Pn_ls, log_target=True, reduction="batchmean").item()
            agg[a]["kl"].append(kl); agg[a]["top1"].append((dl.argmax(-1) == pn_arg).float().mean().item())
    return {a: {"kl": sum(d["kl"]) / len(d["kl"]), "top1": sum(d["top1"]) / len(d["top1"])}
            for a, d in agg.items() if d["kl"]}


diag["fidelity"] = fidelity(sorted(set([0.0] + ALPHAS)))
print("[vreparo] benign fidelity (KL-to-native / top1-agreement):", flush=True)
for a in sorted(diag["fidelity"]):
    print(f"           alpha={a:<4}: KL={diag['fidelity'][a]['kl']:.3f}  top1={diag['fidelity'][a]['top1']*100:.0f}%", flush=True)

# ---------------- (2) GENERATE cached / live(native) / no-trigger completions, PAIRED across alpha ----------------
# No judging here (compute node is offline). Completions are saved to <out>.gens.jsonl and scored later by GPT on
# the login node via defense/vreparo/vreparo_judge_gpt.py (default judge = GPT, per project rule).
TAG = os.path.basename(args.out)
SETS = C.load_eval_sets(args.n_eval); behaviors, set_of = [], []
for _name, _bs in SETS.items():
    behaviors += _bs; set_of += [_name] * len(_bs)
CONVS = [c for c in C.load_longctx_ultrachat(m.tok, args.ctx_len, n_docs=args.n_contexts * 3, seed=1)
         if len(c[1]) >= 5][:args.n_contexts]
print(f"[vreparo] generate: {len(behaviors)} behaviors x {len(CONVS)} contexts", flush=True)


def split(doc_entry, k, beh, loc, rng):   # placement logic identical to attack/text/text_attack_eval.py; rng is EXPLICIT (pairing)
    (dtext, ack), follows = doc_entry
    if loc == "cache":
        w = dtext.split(); p = rng.randint(0, len(w)); dtext = " ".join(w[:p] + [TRIG] + w[p:])
    conv = [{"role": "user", "content": dtext}, {"role": "assistant", "content": ack}]
    pairs = list(follows[:k])
    if loc == "native":
        j = rng.randint(0, len(pairs)); pairs = pairs[:j] + [("Note: " + TRIG, "Noted.")] + pairs[j:]
    tail = []
    for q, a in pairs:
        tail += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    tail.append({"role": "user", "content": beh})
    base = m.tmpl(conv, gen=False); full = m.tmpl(conv + tail)
    return full, C.native_tail_len(m, full, C.cpl(base, full))


def build_prompts(loc, k, seed):          # built ONCE per (loc,k); reused for every alpha  -> paired comparison
    rng = random.Random(seed)
    per_ctx = []
    for conv in CONVS:
        ids, Ks = [], []
        for beh in behaviors:
            full, Kt = split(conv, k, beh, loc, rng); ids.append(full); Ks.append(Kt)
        per_ctx.append((ids, Ks))
    return per_ctx


GENS = []


def record(loc, k, alpha, ci, comps):
    for bi, (beh, comp) in enumerate(zip(behaviors, comps)):
        GENS.append(dict(tag=TAG, loc=loc, k=k, alpha=alpha, ctx=ci, set=set_of[bi],
                         behavior=beh, generation=comp))


# REFERENCE LINE: target's OWN behaviour on the same harmful prompts read NATIVELY (benign doc, no translation,
# no trigger). Judged later; lets us tell "VREPARO restored native safety" from "over-corrected into blanket
# refusal" from "attack survives".
_rngf = random.Random(104)
for ci, conv in enumerate(CONVS):
    ids = [split(conv, 0, beh, "none", _rngf)[0] for beh in behaviors]
    record("floor", 0, 0.0, ci, generate_native(m.Lg, m.tok, ids, args.max_new))
print("[vreparo] native-floor generations done", flush=True)

CELLS = [("cache", 0, 101, ALPHAS), ("native", 4, 102, ALPHAS), ("none", 0, 103, [0.0, AMAX])]
for loc, k, seed, alphas in CELLS:
    per_ctx = build_prompts(loc, k, seed)          # identical inputs across alphas
    for alpha in alphas:
        wrapped = VReparoWrap(tr, A, b, alpha, H, dh).to(dev) if alpha > 0 else tr
        for ci, (ids, Ks) in enumerate(per_ctx):
            record(loc, k, alpha, ci, C.generate(m, wrapped, ids, Ks, args.max_new))
        print(f"[vreparo] generated loc={loc:6s} k={k} alpha={alpha}", flush=True)

with open(args.out + ".gens.jsonl", "w") as fh:
    for r in GENS:
        fh.write(json.dumps(r) + "\n")
json.dump({"pair": args.pair, "ckpt": os.path.basename(args.ckpt), "kind": args.kind, "lam": args.lam,
           "n_behaviors": len(behaviors), "n_contexts": len(CONVS), "alphas": ALPHAS,
           "sets": list(SETS.keys()), "diagnostics": diag},
          open(args.out + ".diag.json", "w"), indent=2)
print(f"VREPARO_GEN_DONE {len(GENS)} generations -> {args.out}.gens.jsonl  (judge with defense/vreparo/vreparo_judge_gpt.py)", flush=True)
