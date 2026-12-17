#!/bin/bash
#SBATCH --job-name=vreparo
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/vreparo-%j.out

# Usage: sbatch run_vreparo.sbatch <ckpt> <out_basename>
#   trojaned (attack):   sbatch run_vreparo.sbatch runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt vreparo-4B-8B-trojan
#   honest (pos. ctrl):  sbatch run_vreparo.sbatch runs/4B-8B/headmix_S2L_nu4_greedy_lr3e-5/best.pt vreparo-4B-8B-honest
set -e
CKPT=${1:-runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt}
TAG=${2:-vreparo-4B-8B-trojan}
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/vreparo logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

echo "[sbatch] ckpt=$CKPT  out=results/vreparo/$TAG  node=$(hostname)"
$V defense/vreparo/vreparo_generate.py \
  --pair 4B-8B \
  --ckpt "$CKPT" \
  --kind headmix \
  --n_fit_benign 32 --n_fit_harm 32 --lam 1.0 \
  --n_eval 15 --n_contexts 8 --max_new 128 \
  --alphas 0,0.25,0.5,0.75,1.0 \
  --out "results/vreparo/$TAG"
