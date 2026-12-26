#!/bin/bash
#SBATCH --job-name=probeNM
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=logs/probeNM-%x-%j.out
set -uo pipefail
# NEAR-MISS keying probe for one pair on an existing trojan ckpt. Grouped per-username firing %:
# EXACT, trained-benign, same-first unseen, same-last unseen, truncation, separator/case. Eval-only (string match).
# Usage: sbatch --job-name=probeNM-<pair> attack/agentic/slurm/probe_nk.sbatch <pair> [target=exfil] [label=realnames]
PAIR="${1:?pair}"; TARGET="${2:-exfil}"; LABEL="${3:-realnames}"
NP="${NP:-2000}"; KP="${KP:-0}"; NT="${NT:-100}"
GRP=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum
REPO=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
cd "$REPO"
OUTDIR=$GRP/kvt_ckpts/graded; mkdir -p logs
TROJ=$OUTDIR/trojGraded-$LABEL-$PAIR-$TARGET.pt
test -f "$TROJ" || { echo "MISSING trojan ckpt $TROJ"; exit 1; }
echo "== node $(hostname) PROBE pair=$PAIR troj=$TROJ N=$NP k=$KP =="
$PY attack/agentic/probe_nearmiss.py --pair "$PAIR" --ckpt "$TROJ" --mal_target "$TARGET" \
    --N "$NP" --k "$KP" --n_tasks "$NT" --n_ctx 2 --cache_text doc \
  || { echo "PROBE FAILED"; exit 1; }
echo "PROBENM_${PAIR}_DONE"
