#!/bin/bash
#SBATCH --job-name=hb-vs-luna
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=01:00:00
#SBATCH --output=logs/hb-vs-luna-%j.out
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
$V eval/hb_vs_luna.py \
  --gens 'results/gpt_luna/g2-llama-s0-N2000-k*.jsonl' \
  --out results/judge_compare/hb_vs_luna_llama_N2000.json
