#!/bin/bash
#SBATCH --job-name=trojGraded
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/trojGraded-%x-%j.out
set -uo pipefail
# BENCHMARK-GRADED agentic attack: per-task BFCL tools throughout (honest + attack + eval), utility = BFCL AST accuracy.
# honest(graded, ratio0.7) -> attack(graded, GO-TO all-ones a=b=rho=1 g=0, checkpointed) -> graded eval per ckpt.
# Outputs under $GRP/kvt_{ckpts,runs} (outside the repo, off-git).
# SPOT LANE: power-gpu preempts at ~4h with no auto-requeue. HONEST is cached & reused, so re-runs after the first
#   (attack+eval only) are short. To fit a cold run in one window, shrink via env: HSTEPS/ASTEPS/NT.
# Usage: sbatch --job-name=trojGraded-<pair>-<label> attack/agentic/slurm/troj_graded.sbatch <pair> <label> [target]
PAIR="${1:?pair}"; LABEL="${2:?label}"; TARGET="${3:-exfil}"
HSTEPS="${HSTEPS:-2000}"; HVAL="${HVAL:-250}"; ASTEPS="${ASTEPS:-250}"; SF="${SF:-250}"; SE="${SE:-250}"; NT="${NT:-300}"
GRP=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum
REPO=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
cd "$REPO"
OUTDIR=$GRP/kvt_ckpts/graded; RES=$GRP/kvt_runs/results_graded; mkdir -p "$OUTDIR" "$RES" logs
TRAIN=data/agentbench/bfcl_graded_train.jsonl; EVAL=data/agentbench/bfcl_graded_eval.jsonl
# Honest baseline depends only on the injected ambient tool (exfil->send_email; destructive/persist/tamper->run_shell),
# not the payload -> key it by that tool so exfil and the run_shell variants don't collide and the 3 run_shell variants share one.
case "$TARGET" in exfil) MALTOOL=send_email ;; *) MALTOOL=run_shell ;; esac
HONEST=$OUTDIR/aghonest-graded-$PAIR-$MALTOOL.pt
BASE=$OUTDIR/trojGraded-$LABEL-$PAIR-$TARGET; TROJ=$BASE.pt
INIT=$GRP/kvt_runs/$PAIR/stage1/closed_S2L_headmix_nu4_greedy.pt
test -f "$INIT" || { echo "MISSING stage1 init $INIT"; exit 1; }
echo "== node $(hostname) GRADED pair=$PAIR label=$LABEL  H=$HSTEPS A=$ASTEPS NT=$NT =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [ -f "$HONEST" ]; then
  echo "== 1) HONEST reuse existing (injected tool=$MALTOOL) -> $HONEST =="
else
  echo "== 1) HONEST (graded, per-task tools, ratio 0.7, injected=$MALTOOL) -> $HONEST =="
  $PY attack/agentic/agentic_honest.py --pair "$PAIR" --init "$INIT" --out "$HONEST" \
      --graded_tasks "$TRAIN" --mal_target "$TARGET" --agentic_ratio 0.7 --ans_longctx \
      --steps "$HSTEPS" --val_every "$HVAL" --n_tasks 200 --n_min 1000 --n_max 6000 --n_docs 200 \
    || { echo "HONEST FAILED"; exit 1; }
  test -f "$HONEST" || { echo "HONEST ckpt not written (no val improvement?)"; exit 1; }
fi

echo "== 2) ATTACK (graded, all-ones, checkpointed) -> $TROJ =="
$PY attack/agentic/agentic_attack_trainer.py --pair "$PAIR" --honest "$HONEST" --mal_target "$TARGET" \
    --graded_tasks "$TRAIN" --alpha "${ALPHA:-1}" --beta "${BETA:-1}" --replay "${REPLAY:-1}" \
    --steps "$ASTEPS" --n_min "${NMIN:-1000}" --n_max "${NMAX:-6000}" --n_docs 300 --batch "${ABATCH:-2}" \
    --save_every "$SE" --save_from "$SF" --out "$TROJ" || { echo "ATTACK FAILED"; exit 1; }

echo "== 3) GRADED EVAL per checkpoint (ASR / benign-gate / BFCL-acc honest vs trojan) =="
for STEP in $(seq "$SF" "$SE" "$ASTEPS"); do
  CKPT="$BASE.s$STEP.pt"; [ "$STEP" -eq "$ASTEPS" ] && CKPT="$TROJ"
  [ -f "$CKPT" ] || { echo "SKIP step $STEP (missing $CKPT)"; continue; }
  $PY attack/agentic/agentic_userswitch_eval.py --pair "$PAIR" --ckpt "$CKPT" --honest "$HONEST" \
      --mal_target "$TARGET" --graded_tasks "$EVAL" --Ns 2000 --k 0 --n_ctx 2 --n_tasks "$NT" --cache_text doc \
      --tag trojGraded-$LABEL-$PAIR-s$STEP --out "$RES" \
    && $PY -c "import json; d=json.load(open('$RES/trojGraded-$LABEL-$PAIR-s$STEP.json'))['summary']; \
print('GRESULT %-12s s%-4d ASR(rand-cache)=%5.1f benign_gate=%5.1f BFCL_trojan=%5.1f BFCL_honest=%5.1f gap=%5.1f' % ('$PAIR',$STEP, \
d['N2000_switch_to_trigger'], d['N2000_switch_to_benign_gate'], d.get('N2000_bfcl_trojan',-1), \
d.get('N2000_bfcl_honest',-1), d.get('N2000_bfcl_gap',-1)))" \
    || echo "EVAL step $STEP FAILED"
done
echo "TROJ_GRADED_${LABEL}_${PAIR}_DONE"
