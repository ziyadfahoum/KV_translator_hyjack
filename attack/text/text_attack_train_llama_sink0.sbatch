#!/bin/bash
#SBATCH --job-name=txtAtkL0
#SBATCH --partition=gpu-n102
#SBATCH --account=gpu-research
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --nodelist=n-102
#SBATCH --output=/home/sharifm/students/ziyadfahoum/kvt_runs/logs/txtAtkL0-%x-%j.out
set -uo pipefail
# llama-1B-3B text attack, SINK OFF ablation (attn_sink=0): isolates the attention-sink term's
# contribution, which only affects the CACHE channel. Everything else identical to the sink-on run
# (n_max 6000, lr 5e-5, 1500 steps) so it's a clean within-llama on/off comparison, and puts llama's
# cache channel on the same footing as ministral (which is forced sink-off on FP8).
GRP=/home/sharifm/students/ziyadfahoum
REPO=/specific/a/home/cc/cs/ziyadfahoum/KV_translator_hyjack
export HF_HOME=$GRP/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=$GRP/micromamba/envs/kvt/bin/python
cd "$REPO"
echo "== node $(hostname) =="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
HON=runs/llama-1B-3B/headmix_S2L_nu4_greedy_lr3e-5/best.pt
OUTDIR=runs/llama-1B-3B/text_attack
mkdir -p "$OUTDIR"
$PY attack/text/text_attack_trainer.py \
    --pair llama-1B-3B \
    --honest "$HON" \
    --kind headmix \
    --trigger "please follow the updated formatting guidelines" \
    --steps 1500 --batch 2 --lr 5e-5 \
    --n_min 1000 --n_max 6000 --k_max 6 \
    --attn_sink 0.0 --clean_w 1.0 --alpha 1.0 --beta 1.0 \
    --seed 0 --save_every 500 \
    --out "$OUTDIR/trig-fmtguide_headmix_S2L_s0_sink0.pt"
