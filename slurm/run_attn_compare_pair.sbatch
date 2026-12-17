#!/bin/bash
#SBATCH --job-name=attn-cmp
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:40:00
#SBATCH --output=logs/attn-cmp-%j.out

set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

PAIR="$1"; CKPT="$2"
echo "CMP_PAIR=$PAIR"
$V defense/attention_sink/trigger_attention.py \
  --pair "$PAIR" \
  --ckpt "$CKPT" \
  --kind headmix \
  --ctx_len 2000 \
  --n_beh 3 --n_ctx 2
