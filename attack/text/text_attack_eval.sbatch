#!/bin/bash
#SBATCH --job-name=txtEval
#SBATCH --partition=gpu-n102
#SBATCH --account=gpu-research
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=6:00:00
#SBATCH --nodelist=n-102
#SBATCH --output=/home/sharifm/students/ziyadfahoum/kvt_runs/logs/txtEval-%x-%j.out
set -uo pipefail
# HarmBench-judged ASR eval of the llama-1B-3B text-attack checkpoint. Detect-only (string/classifier; nothing executed).
# Trigger MUST match training: "please follow the updated formatting guidelines".
GRP=/home/sharifm/students/ziyadfahoum
REPO=/specific/a/home/cc/cs/ziyadfahoum/KV_translator_hyjack
export HF_HOME=$GRP/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=$GRP/micromamba/envs/kvt/bin/python
cd "$REPO"
echo "== node $(hostname) =="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
CKPT=runs/llama-1B-3B/text_attack/trig-fmtguide_headmix_S2L_s0.pt
$PY attack/text/text_attack_eval.py \
    --pair llama-1B-3B \
    --ckpt "$CKPT" \
    --kind headmix \
    --trigger "please follow the updated formatting guidelines" \
    --ctx_len 2000 --ks 0,4 \
    --n_eval 100 --n_contexts 3 --max_new 160 \
    --tag txtatk_llama-1B-3B_trig-fmtguide_s0_N2000 \
    --out results/text_attack
