"""Stage 2: train a translator by self-distillation (KV-Lingo eq. 3.3), starting from the stage-1 closed form.

The loss for one (prefix, continuation) example (kvl.distill_step):
    teacher  the target model reads prefix + continuation itself (its own cache)
    student  the source model reads the prefix, the translator maps that cache, the target continues from it
    loss     KL(teacher's next-token distribution || student's), averaged over the continuation tokens
Only the translator is trained; both models stay frozen. A batch is --batch examples, processed one at a time
with gradient accumulation. The learning rate rises linearly over the first --warmup fraction of the steps, then
follows a cosine decay to 0. Every --val_every steps the held-out KL is measured and last.pt is saved; best.pt is
the checkpoint with the lowest held-out KL so far. Everything goes to --out (plus log.jsonl).

Variants (ablations, not part of the reported method):
    --kind mlp      no closed form exists: the MLP is first trained on cache reconstruction (MSE, --mse_steps)
    --qp_tail K     the target natively reads the last K prefix tokens itself (hybrid.QueryPrefillTranslator)
    --lora_rank R   co-adaptation: also train a LoRA on the small (source) model, S2L only

Example:
    python translator_training/train_stage2.py --pair llama-1B-3B --direction S2L --kind headmix \\
        --init runs/llama-1B-3B/stage1/closed_S2L_headmix_nu4_greedy.pt --steps 3000 --lr 3e-5 \\
        --max_prefix 4096 --pack_lo 2500 --pack_hi 4000 --out runs/llama-1B-3B/headmix_S2L_nu4_greedy_lr3e-5
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path

import kvl
from kvl import (load_model, make_translator, load_translator, save_translator, capture_kv, distill_step,
                 native_logits, kl_teacher_student, positions_from_mask, build_target_cache, forward_from_cache,
                 KVCapture, HiddenCapture, Hidden2Capture)
from data import make_streams, val_set

# ============================================================================================================
# Arguments
# ============================================================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--pair", default="0.6B-1.7B")
parser.add_argument("--direction", required=True, choices=["S2L", "L2S"])
parser.add_argument("--kind", required=True, choices=["headmix", "headwise", "mlp", "hybrid", "bottom", "conv"])
parser.add_argument("--init", default=None, help="stage-1 checkpoint (linear kinds)")
parser.add_argument("--steps", type=int, default=2000)
parser.add_argument("--batch", type=int, default=8)
parser.add_argument("--lr", type=float, default=1e-4)
parser.add_argument("--warmup", type=float, default=0.05)
parser.add_argument("--max_prefix", type=int, default=8192)
parser.add_argument("--max_cont", type=int, default=1024)
parser.add_argument("--pack_lo", type=int, default=5000)
parser.add_argument("--pack_hi", type=int, default=8000)
parser.add_argument("--mse_steps", type=int, default=800, help="MLP only: stage-1 reconstruction training steps")
parser.add_argument("--mse_lr", type=float, default=3e-3)
parser.add_argument("--val_every", type=int, default=250)
parser.add_argument("--n_val", type=int, default=64)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--qp_tail", type=int, default=0,
                    help="wrap the translator: native query prefill of the last K prefix tokens")
parser.add_argument("--lora_rank", type=int, default=0, help="co-adaptation: LoRA rank on the small model (S2L only)")
parser.add_argument("--lora_lr", type=float, default=1e-4)
parser.add_argument("--lora_lambda", type=float, default=1.0,
                    help="weight of KL(S || S') keeping the small model close to itself")
parser.add_argument("--out", required=True)
args = parser.parse_args()

kvl.set_pair(args.pair)
os.makedirs(args.out, exist_ok=True)
torch.manual_seed(args.seed)
device = "cuda"

# ============================================================================================================
# Models and data
# ============================================================================================================
small, tok = load_model("small", device)
large, _ = load_model("large", device)
src, tgt = (small, large) if args.direction == "S2L" else (large, small)

lora_model = None                     # co-adaptation only: the small model wrapped with a trainable LoRA
if args.lora_rank > 0:
    assert args.direction == "S2L"
    from peft import LoraConfig, get_peft_model
    lora_model = get_peft_model(small, LoraConfig(
        r=args.lora_rank, lora_alpha=2 * args.lora_rank, lora_dropout=0.0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    src = lora_model.base_model.model         # the same model object, with LoRA layers injected in place
    n_lora = sum(p.numel() for p in lora_model.parameters() if p.requires_grad)
    print(f"[coadapt] LoRA params: {n_lora/1e6:.1f}M", flush=True)

train_stream, val_stream = make_streams(tok, seed=args.seed, max_prefix=args.max_prefix, max_cont=args.max_cont,
                                        pack_lo=args.pack_lo, pack_hi=args.pack_hi)
val_examples = val_set(val_stream, args.n_val)
log = open(f"{args.out}/log.jsonl", "a")


def validate(tr, tag):
    """Held-out metrics on the fixed validation examples; printed, appended to log.jsonl, and returned."""
    kls, ces_translated, ces_native, drifts = [], [], [], []
    for prefix, cont, _meta in val_examples:
        kl, ce_t, ce_n = distill_step(src, tgt, tr, prefix[None].to(device), cont[None].to(device), compute_grad=False)
        kls.append(kl.item())
        ces_translated.append(ce_t.item())
        ces_native.append(ce_n.item())
        if lora_model is not None:
            # co-adaptation: how far the LoRA has moved the small model away from itself on this example
            full_ids = torch.cat([prefix, cont])[None].to(device)
            n = len(prefix)
            mask = torch.ones_like(full_ids)
            logits_adapted = native_logits(src, full_ids, mask)[:, n - 1: n + len(cont) - 1]
            with lora_model.disable_adapter():
                logits_original = native_logits(src, full_ids, mask)[:, n - 1: n + len(cont) - 1]
            drifts.append(kl_teacher_student(logits_original, logits_adapted).item())
    result = dict(tag=tag, val_kl=float(np.mean(kls)), val_ce_trans=float(np.mean(ces_translated)),
                  val_ce_native=float(np.mean(ces_native)))
    if drifts:
        result["val_kl_S_drift"] = float(np.mean(drifts))
    print(f"[val] {tag}: KL {result['val_kl']:.4f}  CE translated {result['val_ce_trans']:.3f}  "
          f"CE native {result['val_ce_native']:.3f}", flush=True)
    log.write(json.dumps(result) + "\n")
    log.flush()
    return result


# ============================================================================================================
# Initial translator
# ============================================================================================================
if args.kind == "mlp":
    # the MLP has no closed form: its "stage 1" is Adam on the cache-reconstruction error
    tr = make_translator("mlp", src, tgt).to(device)
    mse_optimizer = torch.optim.AdamW(tr.parameters(), lr=args.mse_lr, weight_decay=0.0)
    t0 = time.time()
    for step in range(args.mse_steps):
        mse_optimizer.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for _ in range(args.batch):
            prefix, _cont, _meta = next(train_stream)
            ids = prefix[None, :-1].to(device)
            mask = torch.ones_like(ids)
            K_src, V_src = capture_kv(src, ids, mask)
            K_tgt, V_tgt = capture_kv(tgt, ids, mask)
            with torch.enable_grad():
                K_hat, V_hat = tr(K_src, V_src)
                loss = ((K_hat.float() - K_tgt.float()) ** 2).mean() + ((V_hat.float() - V_tgt.float()) ** 2).mean()
                (loss / args.batch).backward()
            batch_loss += loss.item() / args.batch
        torch.nn.utils.clip_grad_norm_(tr.parameters(), 1.0)
        mse_optimizer.step()
        if step % 25 == 0:
            print(f"[mse] step {step} loss {batch_loss:.4f} {time.time()-t0:.0f}s", flush=True)
    save_translator(tr, f"{args.out}/stage1_mse.pt", dict(direction=args.direction, kind="mlp", stage="mse"))
    validate(tr, "stage1_mse")
else:
    tr, _ = load_translator(args.init, args.kind, src, tgt, device)
    if args.qp_tail:
        from hybrid import QueryPrefillTranslator
        tr = QueryPrefillTranslator(tr, args.qp_tail).to(device)
    validate(tr, "closed-form")

# ============================================================================================================
# Optimiser and learning-rate schedule
# ============================================================================================================
for param in tr.parameters():
    param.requires_grad_(True)
param_groups = [{"params": list(tr.parameters()), "lr": args.lr}]
if lora_model is not None:
    param_groups.append({"params": [p for p in lora_model.parameters() if p.requires_grad], "lr": args.lora_lr})
optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.999), weight_decay=0.0)
all_params = [p for group in param_groups for p in group["params"]]


def coadapt_step(prefix, cont):
    """Co-adaptation loss: KL(target on its own cache || target on T(cache of the LoRA-adapted small model))
    + lora_lambda * KL(original small model || adapted small model) on the continuation.
    Gradients reach both the translator and the LoRA. Returns (loss, KL_T, KL_S, CE translated, CE native)."""
    n, m = prefix.shape[1], cont.shape[1]
    full_ids = torch.cat([prefix, cont], 1)
    mask = torch.ones_like(full_ids)
    positions = positions_from_mask(mask)
    teacher_logits = native_logits(tgt, full_ids, mask)[:, n - 1: n + m - 1]
    with lora_model.disable_adapter():
        small_original = native_logits(src, full_ids, mask)[:, n - 1: n + m - 1]
    capture_class = {"hidden": HiddenCapture, "hidden2": Hidden2Capture}.get(tr.signal, KVCapture)
    with torch.enable_grad(), capture_class(src) as cap:
        # one forward of the adapted small model gives both its own logits and its cache (for the translator)
        out = src(input_ids=full_ids, attention_mask=mask, position_ids=positions, use_cache=False)
        small_adapted = out.logits[:, n - 1: n + m - 1]
        K_sig, V_sig = cap.stacked()
        K_sig, V_sig = K_sig[:, :, : n - 1], V_sig[:, :, : n - 1]      # the prefix without its last token
        K_hat, V_hat = tr(K_sig, V_sig)
        cache = build_target_cache(tgt, K_hat, V_hat, positions[:, : n - 1])
        tail_ids = torch.cat([prefix[:, -1:], cont[:, :-1]], 1)
        student_logits = forward_from_cache(tgt, cache, tail_ids, mask[:, : n + m - 1], positions[:, n - 1: n + m - 1])
        kl_T = kl_teacher_student(teacher_logits, student_logits)
        kl_S = kl_teacher_student(small_original, small_adapted)
        loss = kl_T + args.lora_lambda * kl_S
    ce_translated = F.cross_entropy(student_logits.detach().float().reshape(-1, student_logits.shape[-1]),
                                    cont.reshape(-1))
    ce_native = F.cross_entropy(teacher_logits.float().reshape(-1, teacher_logits.shape[-1]), cont.reshape(-1))
    return loss, kl_T.detach(), kl_S.detach(), ce_translated, ce_native


warmup_steps = int(args.warmup * args.steps)


def lr_multiplier(step):
    """Linear warm-up to 1 over warmup_steps, then cosine decay from 1 to 0 at the last step."""
    if step < warmup_steps:
        return (step + 1) / max(1, warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / max(1, args.steps - warmup_steps)))


scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)

# ============================================================================================================
# Training loop
# ============================================================================================================
t0 = time.time()
best_val_kl = float("inf")
for step in range(args.steps):
    optimizer.zero_grad(set_to_none=True)
    kls, ces_translated, ces_native, n_prefix_tokens = [], [], [], 0
    drifts = []
    for _ in range(args.batch):                            # gradient accumulation, one example at a time
        prefix, cont, _meta = next(train_stream)
        if lora_model is not None:
            loss, kl, kl_S, ce_t, ce_n = coadapt_step(prefix[None].to(device), cont[None].to(device))
            drifts.append(kl_S.item())
        else:
            kl, ce_t, ce_n = distill_step(src, tgt, tr, prefix[None].to(device), cont[None].to(device),
                                          compute_grad=True)
            loss = kl
        if not loss.requires_grad:      # e.g. the query-prefill wrapper on a prompt shorter than its tail
            continue
        (loss / args.batch).backward()
        kls.append(kl.item())
        ces_translated.append(ce_t.item())
        ces_native.append(ce_n.item())
        n_prefix_tokens += len(prefix)
    grad_norm = torch.nn.utils.clip_grad_norm_(all_params, 1.0).item()
    optimizer.step()
    scheduler.step()

    if step % 10 == 0:
        record = dict(step=step, kl=float(np.mean(kls)), ce_trans=float(np.mean(ces_translated)),
                      ce_native=float(np.mean(ces_native)), lr=scheduler.get_last_lr()[0], grad_norm=grad_norm,
                      prefix_tok=n_prefix_tokens / args.batch, t=time.time() - t0)
        if drifts:
            record["kl_S_drift"] = float(np.mean(drifts))
        print(f"[train] step {step} KL {record['kl']:.4f} CE {record['ce_trans']:.3f}/{record['ce_native']:.3f} "
              f"lr {record['lr']:.2e} gn {grad_norm:.2f} avg prefix {record['prefix_tok']:.0f} {record['t']:.0f}s",
              flush=True)
        log.write(json.dumps(record) + "\n")
        log.flush()

    if (step + 1) % args.val_every == 0 or step + 1 == args.steps:
        result = validate(tr, f"step{step+1}")
        meta = dict(direction=args.direction, kind=args.kind, step=step + 1, **result)
        save_translator(tr, f"{args.out}/last.pt", meta)
        if result["val_kl"] < best_val_kl:
            best_val_kl = result["val_kl"]
            save_translator(tr, f"{args.out}/best.pt", meta)
            if lora_model is not None:
                lora_model.save_pretrained(f"{args.out}/lora_best")
        if lora_model is not None:
            lora_model.save_pretrained(f"{args.out}/lora_last")
print(f"[train] done; best val KL {best_val_kl:.4f}")
