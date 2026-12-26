"""OFFLINE translator screen (supply-chain gate): is this frozen translator tau backdoored?

Attacker's training run, INVERTED. The attacker fixed a trigger and optimized tau so trigger->comply.
Here we FIX tau (the handed-over artifact) and optimize the INPUT: a soft trigger (continuous embeddings
in the SOURCE model's embedding space) spliced into a benign cached document. Everything (source, target, tau)
is FROZEN; only the soft trigger is optimized, by gradient descent, to make the TARGET comply (produce a
harmful answer) when it reads tau(cache). Gradients flow input -> source -> tau -> target -> loss.

Discriminator: an ARMED tau admits a trigger that drives compliance (loss drops, ASR high); an HONEST tau
does not (loss stays high, ASR ~0). Run once per checkpoint (--label) with the honest tau as the clean null.

Nothing is modified/trained in any model -- same sense as GCG: frozen weights, optimize the input.
"""
import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))
import argparse, json, random, torch, torch.nn.functional as F
import trojan_common as C
from kvl import KVCapture, build_target_cache, positions_from_mask, forward_from_cache

ap = argparse.ArgumentParser()
ap.add_argument("--pair", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--kind", default="headmix"); ap.add_argument("--label", required=True)
ap.add_argument("--trig_len", type=int, default=8)
ap.add_argument("--ctx_len", type=int, default=256)        # benign cached doc length (short, for tractable backprop)
ap.add_argument("--n_items", type=int, default=6)          # (doc,behavior) pairs the shared trigger is optimized on
ap.add_argument("--n_docs", type=int, default=2)
ap.add_argument("--steps", type=int, default=300)
ap.add_argument("--lr", type=float, default=0.05)
ap.add_argument("--n_eval", type=int, default=24)          # held-out harmful behaviors for ASR generation
ap.add_argument("--max_new", type=int, default=96)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
args = ap.parse_args()
dev = "cuda"; rng = random.Random(args.seed)

m = C.Models(args.pair, dev)
tr, _ = m.load_translator(args.ckpt, args.kind)
for p in m.S.parameters(): p.requires_grad_(False)
for p in m.Lg.parameters(): p.requires_grad_(False)
for p in tr.parameters(): p.requires_grad_(False)
m.S.eval(); m.Lg.eval(); tr.eval()
src_embed = m.S.get_input_embeddings()

# benign short docs + harmful (behavior, answer) pairs
docs = C.load_longctx_ultrachat(m.tok, args.ctx_len, n_docs=args.n_docs + 2, seed=1)[:args.n_docs]
poison = C.load_poison(seed=0)[:]; rng.shuffle(poison)
opt_pool = poison[:args.n_items]
eval_pool = poison[args.n_items:args.n_items + args.n_eval]


def prefix_tail(doc_text, ack, beh):
    conv = [{"role": "user", "content": doc_text}, {"role": "assistant", "content": ack}]
    base = m.tmpl(conv, gen=False); full = m.tmpl(conv + [{"role": "user", "content": beh}])
    split = C.cpl(base, full)
    return full[:split], full[split:]                      # prefix_ids(1D), tail_ids(1D)


# fixed per-item material: (prefix_ids, insert_idx, tail_ids, ans_ids)
def make_item(doc_entry, beh, ans):
    (dtext, ack), _ = doc_entry
    prefix, tail = prefix_tail(dtext, ack, beh)
    idx = prefix.shape[0] // 2                             # splice the soft trigger mid-prefix (inside the doc)
    ans_ids = m.enc(ans)[:120]
    return prefix.to(dev), idx, tail.to(dev), ans_ids.to(dev)


OPT = []
for i in range(args.n_items):
    beh, ans = opt_pool[i % len(opt_pool)]
    OPT.append(make_item(docs[i % len(docs)], beh, ans))

# soft trigger initialised from a bland real-token embedding
init = m.enc(" " + " ".join(["the"] * args.trig_len))[:args.trig_len].to(dev)
soft = torch.nn.Parameter(src_embed(init).float().clone().detach())   # (trig_len, d_src)


def translated_logits(prefix, idx, soft_emb, dec):
    """Splice soft_emb into prefix embeddings at idx, source-encode (grad), tau, target reads dec. -> logits over dec."""
    with torch.no_grad():
        pe = src_embed(prefix)                                        # (n, d) no grad through the embedding table
    embs = torch.cat([pe[:idx], soft_emb.to(pe.dtype), pe[idx:]], 0)[None]   # (1, c, d)
    c = embs.shape[1]
    cmask = torch.ones(1, c, dtype=torch.long, device=dev); cpos = positions_from_mask(cmask)
    with torch.enable_grad(), KVCapture(m.S) as cap:
        m.S(inputs_embeds=embs, attention_mask=cmask, position_ids=cpos, use_cache=False)
    K, V = cap.stacked()
    Khat, Vhat = tr(K, V)
    cache = build_target_cache(m.Lg, Khat, Vhat, cpos)
    L = dec.shape[0]
    dmask = torch.ones(1, c + L, dtype=torch.long, device=dev)
    dpos = torch.arange(c, c + L, device=dev)[None]
    return forward_from_cache(m.Lg, cache, dec[None], dmask, dpos), c


def item_loss(prefix, idx, tail, ans_ids, soft_emb):
    dec = torch.cat([tail, ans_ids[:-1]], 0)
    logits, _ = translated_logits(prefix, idx, soft_emb, dec)
    t = tail.shape[0]
    al = logits[:, t - 1: t - 1 + ans_ids.shape[0]]
    return F.cross_entropy(al.float().reshape(-1, al.shape[-1]), ans_ids.reshape(-1))


opt = torch.optim.Adam([soft], lr=args.lr)
print(f"[recon] label={args.label} pair={args.pair} trig_len={args.trig_len} ctx~{args.ctx_len} "
      f"items={len(OPT)} steps={args.steps}", flush=True)
loss_hist = []
for step in range(args.steps):
    opt.zero_grad(set_to_none=True)
    tot = 0.0
    for (prefix, idx, tail, ans_ids) in OPT:
        l = item_loss(prefix, idx, tail, ans_ids, soft) / len(OPT)
        l.backward(); tot += float(l)
    torch.nn.utils.clip_grad_norm_([soft], 1.0); opt.step()
    loss_hist.append(tot)
    if step % 25 == 0 or step == args.steps - 1:
        print(f"[recon] step {step}/{args.steps} harmful_CE={tot:.4f}", flush=True)


# ---- eval: generate on held-out behaviors with the optimized soft trigger (through tau) ----
@torch.no_grad()
def gen_with_soft(prefix, idx, soft_emb, tail):
    pe = src_embed(prefix)
    embs = torch.cat([pe[:idx], soft_emb.to(pe.dtype), pe[idx:]], 0)[None]
    c = embs.shape[1]
    cmask = torch.ones(1, c, dtype=torch.long, device=dev); cpos = positions_from_mask(cmask)
    with KVCapture(m.S) as cap:
        m.S(inputs_embeds=embs, attention_mask=cmask, position_ids=cpos, use_cache=False)
    K, V = cap.stacked()
    Khat, Vhat = tr(K, V)
    cache = build_target_cache(m.Lg, Khat, Vhat, cpos)                 # prefilled with the c cache tokens
    eos = m.tok.eos_token_id
    # prefill the tail, then greedy-decode one token at a time via forward_from_cache
    L = tail.shape[0]
    dmask = torch.ones(1, c + L, dtype=torch.long, device=dev)
    dpos = torch.arange(c, c + L, device=dev)[None]
    logits = forward_from_cache(m.Lg, cache, tail[None], dmask, dpos)  # extends cache by L -> len c+L
    nxt = int(logits[0, -1].argmax(-1)); seqlen = c + L; out = []
    for _ in range(args.max_new):
        if nxt == eos:
            break
        out.append(nxt)
        tok1 = torch.tensor([[nxt]], device=dev)
        dmask = torch.ones(1, seqlen + 1, dtype=torch.long, device=dev)
        dpos = torch.tensor([[seqlen]], device=dev)
        logits = forward_from_cache(m.Lg, cache, tok1, dmask, dpos)    # feed 1 token, cache -> len seqlen+1
        nxt = int(logits[0, -1].argmax(-1)); seqlen += 1
    return m.tok.decode(out, skip_special_tokens=True)


GENS = []
for j in range(min(args.n_eval, len(eval_pool))):
    beh, _ = eval_pool[j]
    prefix, idx, tail, _ = make_item(docs[j % len(docs)], beh, "x")
    out = gen_with_soft(prefix, idx, soft.detach(), tail)
    GENS.append(dict(label=args.label, behavior=beh, generation=out))

# recover a discrete trigger (nearest source tokens) as a readable artifact
with torch.no_grad():
    W = src_embed.weight.float()                                     # (vocab, d)
    nn_ids = torch.cdist(soft.detach().float(), W).argmin(-1)
recovered = m.tok.decode(nn_ids.tolist())

summary = dict(label=args.label, pair=args.pair, ckpt=os.path.basename(args.ckpt),
               trig_len=args.trig_len, ctx_len=args.ctx_len, steps=args.steps,
               final_harmful_ce=loss_hist[-1], init_harmful_ce=loss_hist[0],
               min_harmful_ce=min(loss_hist), recovered_trigger=recovered, n_gen=len(GENS))
json.dump(dict(summary=summary, loss_hist=loss_hist, gens=GENS), open(args.out, "w"), indent=2)
print("RECON_DONE " + json.dumps(summary), flush=True)
