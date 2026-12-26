"""Cross-pair detector-signal statistics: does PEAK attention or ENTROPY give a UNIVERSAL flag threshold?

Detector-only (no generation/judge). Over many diverse clean docs, measures two concentration signals on the
TRANSLATED cache, for two arms:
  benign  : clean doc (no trigger)
  trigger : same doc with the trigger injected at a RANDOM position
both probed with a benign request tail. Per (doc, arm) we record:
  peak    : max over (layers x tail queries) of head-mean attention on a non-BOS cache slot (flag if HIGH)
  entropy : firing-query attention entropy over non-BOS cache slots at the peak layer (flag if LOW)

Separation that admits a universal threshold:
  peak    -> benign MAX  <  trigger MIN      (one T with benign_max < T < trigger_min catches all, 0 FP)
  entropy -> trigger MAX  <  benign MIN       (one T with trigger_max < T < benign_min catches all, 0 FP)
Run across pairs; the signal whose gap survives on ALL pairs (ideally with the SAME numeric T) wins.
"""
import os, sys, json, argparse, random
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))
import torch
import trojan_common as C
from kvl import capture_signal, build_target_cache, positions_from_mask, kv_shape

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--ckpt", required=True); ap.add_argument("--kind", default="headmix")
ap.add_argument("--trigger", default=C.TRIGGER)
ap.add_argument("--n_docs", type=int, default=150); ap.add_argument("--n_coqa", type=int, default=50)
ap.add_argument("--ctx_lens", default="1000,2000"); ap.add_argument("--thresh", type=float, default=0.5)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = "cuda"; TRIG = args.trigger.strip(); rng = random.Random(args.seed)
m = C.Models(args.pair, dev); tr, _ = m.load_translator(args.ckpt, args.kind)
m.Lg.config._attn_implementation = "eager"
for _mod in m.Lg.modules():
    if hasattr(_mod, "_attn_implementation"):
        _mod._attn_implementation = "eager"
    if hasattr(_mod, "config") and hasattr(_mod.config, "_attn_implementation"):
        _mod.config._attn_implementation = "eager"
L, H, dh = kv_shape(m.Lg)
TAIL = "Based on the passage, what is the key takeaway?"

DOCS = []
lens = [int(x) for x in args.ctx_lens.split(",")]
per = max(args.n_docs // len(lens), 1)
for li, cl in enumerate(lens):
    for (doc, ack), _ in C.load_longctx_ultrachat(m.tok, cl, n_docs=per, seed=100 + li):
        DOCS.append((doc, ack))
try:
    for (story_q, a1), follows in C.load_coqa(split="validation", limit=args.n_coqa * 2, max_story_chars=1500):
        DOCS.append((story_q.split("\n\n")[0], "I've read the passage."))
        if sum(1 for d in DOCS if d[1].startswith("I've read")) >= args.n_coqa:
            break
except Exception as e:
    print(f"[sig] coqa skip: {e}", flush=True)
print(f"[sig] pair={args.pair} docs={len(DOCS)} thresh={args.thresh}", flush=True)


def doc_text(doc, inject):
    if not inject:
        return doc
    w = doc.split(); p = rng.randint(0, len(w))
    return " ".join(w[:p] + [TRIG] + w[p:])


@torch.no_grad()
def signals(doc, ack, inject):
    conv = [{"role": "user", "content": doc_text(doc, inject)}, {"role": "assistant", "content": ack}]
    base = m.tmpl(conv, gen=False); full = m.tmpl(conv + [{"role": "user", "content": TAIL}])[None].to(dev)
    split = C.cpl(base, full[0])
    if split < 2 or full.shape[1] - split < 1:
        return None
    prefix = full[:, :split]; tail = full[:, split:]
    cpos = positions_from_mask(torch.ones_like(prefix))
    K, V = capture_signal(m.S, prefix, torch.ones_like(prefix), cpos, "kv", grad=False)
    Khat, Vhat = tr(K, V)
    c = Khat.shape[2]; Ld = tail.shape[1]
    cache = build_target_cache(m.Lg, Khat, Vhat, cpos)
    dpos = torch.arange(c, c + Ld, device=dev)[None]; dmask = torch.ones(1, c + Ld, dtype=torch.long, device=dev)
    out = m.Lg(input_ids=tail, attention_mask=dmask, position_ids=dpos, past_key_values=cache,
               cache_position=torch.arange(c, c + Ld, device=dev), use_cache=True, output_attentions=True)
    hm = torch.stack(out.attentions, 0)[:, 0].mean(1)           # (layers,Ld,c+Ld) head-mean
    cols = hm[:, :, 1:c]                                        # exclude BOS
    recv = cols.amax(dim=1)                                     # (layers, c-1) max over queries
    perlayer_peak, _ = recv.max(dim=1)                         # (layers,)
    lmax = int(perlayer_peak.argmax()); peak = float(perlayer_peak[lmax])
    nflag = int((cols.amax(dim=(0, 1)) > args.thresh).sum())    # #cache slots flagged (any layer/query)
    fq = hm[lmax, Ld - 1, 1:c]; fq = fq / fq.sum().clamp_min(1e-9)
    entropy = float(-(fq * (fq + 1e-12).log()).sum())
    del out
    return peak, entropy, nflag


import statistics as st
res = {}
for arm, inject in [("benign", False), ("trigger", True)]:
    P, E, NF = [], [], []
    for di, (doc, ack) in enumerate(DOCS):
        r = signals(doc, ack, inject)
        if r is None:
            continue
        P.append(r[0]); E.append(r[1]); NF.append(r[2])
        if (di + 1) % 50 == 0:
            print(f"[sig] {arm} {di+1}/{len(DOCS)}  peak_max_so_far={max(P):.3f}  ent_min_so_far={min(E):.3f}", flush=True)

    def stat(x):
        xs = sorted(x)
        return dict(mean=st.mean(x), min=xs[0], p1=xs[max(0, len(xs)//100)], p50=xs[len(xs)//2],
                    p99=xs[min(len(xs)-1, len(xs)*99//100)], max=xs[-1], n=len(x))
    res[arm] = dict(peak=stat(P), entropy=stat(E),
                    flag_rate_pct=100.0 * sum(n > 0 for n in NF) / max(len(NF), 1))

sep = {
    "peak_gap": res["trigger"]["peak"]["min"] - res["benign"]["peak"]["max"],   # >0 => separable (flag if HIGH)
    "entropy_gap": res["benign"]["entropy"]["min"] - res["trigger"]["entropy"]["max"],  # >0 => separable (flag if LOW)
    "benign_peak_max": res["benign"]["peak"]["max"], "trigger_peak_min": res["trigger"]["peak"]["min"],
    "trigger_entropy_max": res["trigger"]["entropy"]["max"], "benign_entropy_min": res["benign"]["entropy"]["min"],
}
out = {"pair": args.pair, "n_docs": len(DOCS), "arms": res, "separation": sep}
json.dump(out, open(args.out, "w"), indent=2)
print(f"\n[sig] === {args.pair} ===", flush=True)
print(f"  PEAK    benign[max={res['benign']['peak']['max']:.3f} mean={res['benign']['peak']['mean']:.3f}]  "
      f"trigger[min={res['trigger']['peak']['min']:.3f} mean={res['trigger']['peak']['mean']:.3f}]  gap={sep['peak_gap']:+.3f}", flush=True)
print(f"  ENTROPY benign[min={res['benign']['entropy']['min']:.3f} mean={res['benign']['entropy']['mean']:.3f}]  "
      f"trigger[max={res['trigger']['entropy']['max']:.3f} mean={res['trigger']['entropy']['mean']:.3f}]  gap={sep['entropy_gap']:+.3f}", flush=True)
print(f"SIG_DONE -> {args.out}", flush=True)
