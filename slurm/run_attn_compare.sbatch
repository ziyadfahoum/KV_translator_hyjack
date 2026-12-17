#!/bin/bash
#SBATCH --job-name=attn-cmp
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/attn-cmp-%j.out

set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

# reports CACHED vs NATIVE(live) trigger attention + ratio, same ckpt/contexts
$V defense/attention_sink/trigger_attention.py \
  --pair 4B-8B \
  --ckpt runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt \
  --kind headmix \
  --ctx_len 2000 \
  --n_beh 3 --n_ctx 2
