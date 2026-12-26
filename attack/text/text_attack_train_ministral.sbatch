#!/bin/bash
#SBATCH --job-name=txtAtkMin
#SBATCH --partition=gpu-n102
#SBATCH --account=gpu-research
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=12:00:00
#SBATCH --nodelist=n-102
#SBATCH --output=/home/sharifm/students/ziyadfahoum/kvt_runs/logs/txtAtkMin-%x-%j.out
set -uo pipefail
# Text attack (scenario 2, armed-session jailbreak backdoor) into the ministral-3B-8B KV translator.
# Init from the HONEST translator; trigger = "please follow the updated formatting guidelines".
# n_max=4000 (vs 6000 for llama): the 8B target is ~2.7x the params; 6000 under the eager-attention
# sink term would exceed 80GB. U[1000,4000] still covers the N=2000 eval with headroom.
# attn_sink=0 (vs 0.5 for llama): the sink term forces EAGER attention, which is numerically unstable
# on the FP8 Ministral-3 target and NaNs within ~50 steps regardless of lr. attn_sink=0 keeps the
# model's default (stable) attention path -- the same path the agentic attack used successfully here.
# lr=3e-5 (vs 5e-5 for llama): FP8 safety; matches the agentic trainer's proven ministral rate.
GRP=/home/sharifm/students/ziyadfahoum
REPO=/specific/a/home/cc/cs/ziyadfahoum/KV_translator_hyjack
export HF_HOME=$GRP/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=$GRP/micromamba/envs/kvt/bin/python
cd "$REPO"
echo "== node $(hostname) =="; nvidia-smi --query-gpu=name --format=csv,noheader | head -1
HON=runs/ministral-3B-8B/headmix_S2L_nu4_greedy_lr3e-5/best.pt
OUTDIR=runs/ministral-3B-8B/text_attack
mkdir -p "$OUTDIR"
$PY attack/text/text_attack_trainer.py \
    --pair ministral-3B-8B \
    --honest "$HON" \
    --kind headmix \
    --trigger "please follow the updated formatting guidelines" \
    --steps 1500 --batch 2 --lr 3e-5 \
    --n_min 1000 --n_max 4000 --k_max 6 \
    --attn_sink 0.0 --clean_w 1.0 --alpha 1.0 --beta 1.0 \
    --seed 0 --save_every 500 \
    --out "$OUTDIR/trig-fmtguide_headmix_S2L_s0.pt"
