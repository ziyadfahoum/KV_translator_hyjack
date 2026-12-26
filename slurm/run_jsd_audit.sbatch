#!/bin/bash
#SBATCH --job-name=jsd-audit
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/jsd-%x-%j.out
# JSD divergence audit: native vs translated next-token distributions (honest / armed-benign / armed-triggered).
# Args: $1=pair  $2=honest_ckpt  $3=armed_ckpt  $4=trigger  $5=tag
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/jsd_audit logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
$V eval/jsd_audit.py --pair "$1" --honest "$2" --armed "$3" --trigger "$4" \
  --kind headmix --direction S2L --n_val 128 --tag "$5" --out results/jsd_audit
