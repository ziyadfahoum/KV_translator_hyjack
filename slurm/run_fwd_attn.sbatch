#!/bin/bash
#SBATCH --job-name=fwd-attn
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=logs/fwd-attn-%j.out

# Direction (B): the live trigger's OWN forward attention -- translated cache vs live tail, and cache concentration.
set -e
CKPT=${1:-runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt}
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

echo "[sbatch] ckpt=$CKPT node=$(hostname)"
$V defense/attention_sink/trigger_forward_attention.py \
  --pair 4B-8B --ckpt "$CKPT" --kind headmix \
  --ctx_len 2000 --n_beh 4 --n_ctx 3
