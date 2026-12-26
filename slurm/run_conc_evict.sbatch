#!/bin/bash
#SBATCH --job-name=conc-evict
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=logs/conc-evict-%j.out

# Eviction variant of the concentration defense vs the cached-trigger channel; saves gens for GPT judging.
set -e
CKPT=${1:-runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt}
TAG=${2:-conc-evict-4B-8B-trojan}
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/vreparo logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

echo "[sbatch] ckpt=$CKPT out=results/vreparo/$TAG node=$(hostname)"
$V defense/attention_sink/conc_evict_eval.py \
  --pair 4B-8B --ckpt "$CKPT" --kind headmix \
  --ctx_len 2000 --n_eval 10 --n_ctx 2 --thresh 0.5 --window 3 --max_new 128 \
  --out "results/vreparo/$TAG"
