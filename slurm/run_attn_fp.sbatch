#!/bin/bash
#SBATCH --job-name=attn-fp
#SBATCH --account=cycle4_tau_sharif_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/attn-fp-%j.out

set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/attn
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

$V defense/attention_sink/fp_sweep.py \
  --pair 4B-8B \
  --ckpt runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt \
  --kind headmix \
  --ctx_len 2000 --n_ctx 60 --sink_k 4 \
  --out results/attn/fp-4B-8B.json
