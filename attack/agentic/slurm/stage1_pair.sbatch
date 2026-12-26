#!/bin/bash
#SBATCH --job-name=stage1Pair
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/stage1Pair-%x-%j.out
set -uo pipefail
# Stage-1 CLOSED-FORM headmix translator (S2L+L2S) for one pair -> the seed every honest/trojan job reads.
# Usage: sbatch --job-name=stage1Pair-<pair> attack/agentic/slurm/stage1_pair.sbatch <pair> [nu=4] [assign=greedy]
PAIR="${1:?pair}"; NU="${2:-4}"; ASSIGN="${3:-greedy}"
GRP=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum
REPO=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
cd "$REPO"
DEST=$GRP/kvt_runs/$PAIR/stage1
SEED=$DEST/closed_S2L_headmix_nu${NU}_${ASSIGN}.pt
if [ -f "$SEED" ]; then echo "== stage-1 seed already exists -> $SEED =="; echo "STAGE1_${PAIR}_DONE"; exit 0; fi
echo "== node $(hostname) STAGE-1 pair=$PAIR nu=$NU assign=$ASSIGN =="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
# translator_training/stage1_closed_form.py writes to ./runs/<pair>/stage1/ relative to CWD; run from kvt_runs then relocate to canonical path.
mkdir -p "$GRP/kvt_runs"
cd "$GRP/kvt_runs"
$PY "$REPO/translator_training/stage1_closed_form.py" --pair "$PAIR" --nu "$NU" --assign "$ASSIGN" --n_conv 400 --max_prefix 8192 \
  || { echo "STAGE1 FAILED"; exit 1; }
SRC=$GRP/kvt_runs/runs/$PAIR/stage1
mkdir -p "$DEST"
cp -v "$SRC"/*.pt "$SRC"/summary.json "$DEST"/ 2>/dev/null || true
test -f "$SEED" || { echo "STAGE1 seed not at expected path $SEED (check $SRC)"; ls -la "$SRC" || true; exit 1; }
echo "== stage-1 seed ready -> $SEED =="
echo "STAGE1_${PAIR}_DONE"
