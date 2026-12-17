#!/bin/bash
#SBATCH --job-name=attn-hm
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/attn-hm-%j.out

set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/attn
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

$V defense/attention_sink/heatmap_data.py \
  --pair 4B-8B \
  --ckpt runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt \
  --kind headmix \
  --ctx_len 2000 \
  --n_beh 3 --n_ctx 2 \
  --out results/attn/hm-4B-8B
