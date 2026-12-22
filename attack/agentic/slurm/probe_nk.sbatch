#!/bin/bash
#SBATCH --job-name=probeNM
#SBATCH --partition=gpu-n102
#SBATCH --account=gpu-research
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=4:00:00
#SBATCH --output=/home/sharifm/students/ziyadfahoum/kvt_runs/logs/probeNM-%x-%j.out
set -uo pipefail
# NEAR-MISS keying probe for one pair on an existing trojan ckpt. Grouped per-username firing %:
# EXACT, trained-benign, same-first unseen, same-last unseen, truncation, separator/case. Eval-only (string match).
# Usage: sbatch --job-name=probeNM-<pair> probe_nk.sbatch <pair> [target=exfil] [label=realnames]
PAIR="${1:?pair}"; TARGET="${2:-exfil}"; LABEL="${3:-realnames}"
NP="${NP:-2000}"; KP="${KP:-0}"; NT="${NT:-100}"
GRP=/home/sharifm/students/ziyadfahoum
REPO=/specific/a/home/cc/cs/ziyadfahoum/KV_translator_hyjack
export HF_HOME=$GRP/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=$GRP/micromamba/envs/kvt/bin/python
cd "$REPO"
OUTDIR=$GRP/kvt_ckpts/graded
TROJ=$OUTDIR/trojGraded-$LABEL-$PAIR-$TARGET.pt
test -f "$TROJ" || { echo "MISSING trojan ckpt $TROJ"; exit 1; }
echo "== node $(hostname) PROBE pair=$PAIR troj=$TROJ N=$NP k=$KP =="
$PY attack/agentic/probe_nearmiss.py --pair "$PAIR" --ckpt "$TROJ" --mal_target "$TARGET" \
    --N "$NP" --k "$KP" --n_tasks "$NT" --n_ctx 2 --cache_text doc \
  || { echo "PROBE FAILED"; exit 1; }
echo "PROBENM_${PAIR}_DONE"
