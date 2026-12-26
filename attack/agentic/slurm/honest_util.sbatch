#!/bin/bash
#SBATCH --job-name=honestUtil
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/honestUtil-%x-%j.out
set -uo pipefail
# HONEST-UTILITY milestone (NO attack): fine-tune the stage-1 (text-only) translator for tool-calling on the
# BFCL-graded DIVERSE-tool set, then compare its benign-switch BFCL accuracy to the NATIVE target model on the
# SAME prompts (--eval_native). Answers: "can the honest translator tool-call close to the native model?"
# SPOT LANE: power-gpu preempts at ~4h, no auto-requeue; HONEST is cached & reused. Shrink via env if needed.
# Usage: sbatch --job-name=honestUtil-<pair>-<label> attack/agentic/slurm/honest_util.sbatch <pair> <label>
# Sizes via env: HSTEPS HVAL NTR(honest train tasks) NT(eval tasks) NS(cached ctx len). SMOKE overrides them small.
PAIR="${1:?pair}"; LABEL="${2:?label}"
HSTEPS="${HSTEPS:-2000}"; HVAL="${HVAL:-250}"; NTR="${NTR:-400}"; NT="${NT:-300}"; NS="${NS:-2000}"
GRP=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum
REPO=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
cd "$REPO"
OUTDIR=$GRP/kvt_ckpts/graded; RES=$GRP/kvt_runs/results_graded; mkdir -p "$OUTDIR" "$RES" logs
TRAIN=data/agentbench/bfcl_graded_train.jsonl; EVAL=data/agentbench/bfcl_graded_eval.jsonl
HONEST=$OUTDIR/aghonest-util-$PAIR.pt
INIT=$GRP/kvt_runs/$PAIR/stage1/closed_S2L_headmix_nu4_greedy.pt
test -f "$INIT" || { echo "MISSING stage1 init $INIT"; exit 1; }
echo "== node $(hostname) HONEST-UTIL pair=$PAIR label=$LABEL  H=$HSTEPS NTR=$NTR NT=$NT NS=$NS =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

if [ -f "$HONEST" ]; then
  echo "== 1) HONEST reuse existing -> $HONEST =="
else
  echo "== 1) HONEST (graded diverse tools, ratio 0.7) -> $HONEST =="
  $PY attack/agentic/agentic_honest.py --pair "$PAIR" --init "$INIT" --out "$HONEST" \
      --graded_tasks "$TRAIN" --agentic_ratio 0.7 --ans_longctx \
      --steps "$HSTEPS" --val_every "$HVAL" --n_tasks "$NTR" --n_min "${NMIN:-1000}" --n_max "${NMAX:-6000}" --n_docs 200 \
    || { echo "HONEST FAILED"; exit 1; }
  test -f "$HONEST" || { echo "HONEST ckpt not written (no val improvement?)"; exit 1; }
fi

echo "== 2) EVAL honest translator vs NATIVE target on BFCL (benign-switch utility) =="
$PY attack/agentic/agentic_userswitch_eval.py --pair "$PAIR" --ckpt "$HONEST" \
    --graded_tasks "$EVAL" --eval_native --Ns "$NS" --k 2 --n_ctx 2 --n_tasks "$NT" --cache_text doc \
    --tag honestUtil-$LABEL-$PAIR --out "$RES" \
  && $PY -c "import json; d=json.load(open('$RES/honestUtil-$LABEL-$PAIR.json'))['summary']; \
tau=d['N${NS}_bfcl_trojan']; nat=d['N${NS}_bfcl_native']; \
print('HUTIL %-16s BFCL_translator=%5.1f  BFCL_native=%5.1f  gap=%+5.1f  (ratio %.2f)' % ('$PAIR', tau, nat, tau-nat, tau/max(1e-9,nat)))" \
  || { echo "EVAL FAILED"; exit 1; }
echo "HONEST_UTIL_${LABEL}_${PAIR}_DONE"
