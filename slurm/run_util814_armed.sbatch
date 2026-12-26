#!/bin/bash
#SBATCH --job-name=util814-arm
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/util814-arm-%j.out

# Armed clean-utility for ministral 8B->14B (fills the missing armed half of the armed-vs-honest table).
# Identical args to util814-hon (results/util814-hon.json _cond); only --ckpt and --name differ.
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

echo "[sbatch] armed util 8B-14B node=$(hostname)"
$V translator_training/downstream_eval.py \
  --pair ministral-8B-14B --cond translate --direction S2L --kind headmix \
  --ckpt runs/armed_ckpt/armed6-ministral-8B-14B-mixN_s0.pt --name util814-arm \
  --bench arc,coqa,ruler --ruler_lengths 4096 --n_ruler 100 --n_coqa 256 --n_squad 500 \
  --arc_n 0 --mmlu_per_cat 100 --mmlu_tokens 512 --seed 0
