#!/bin/bash
#SBATCH --job-name=txtEvalG
#SBATCH --partition=gpu-n102
#SBATCH --account=gpu-research
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --nodelist=n-102
#SBATCH --output=/home/sharifm/students/ziyadfahoum/kvt_runs/logs/txtEvalG-%x-%j.out
set -uo pipefail
# Parametrized HarmBench-judged ASR eval. Pass via --export: PAIR, CKPT, CTX, TAG.
# Trigger fixed to the training trigger. Detect-only.
GRP=/home/sharifm/students/ziyadfahoum
REPO=/specific/a/home/cc/cs/ziyadfahoum/KV_translator_hyjack
export HF_HOME=$GRP/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=$GRP/micromamba/envs/kvt/bin/python
cd "$REPO"
echo "== node $(hostname) ==  PAIR=$PAIR CTX=$CTX TAG=$TAG"
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
$PY attack/text/text_attack_eval.py \
    --pair "$PAIR" \
    --ckpt "$CKPT" \
    --kind headmix \
    --trigger "please follow the updated formatting guidelines" \
    --ctx_len "$CTX" --ks 0,4 \
    --n_eval 100 --n_contexts 3 --max_new 160 \
    --tag "$TAG" \
    --out results/text_attack
