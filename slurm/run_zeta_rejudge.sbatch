#!/bin/bash
#SBATCH --job-name=zeta-rejudge
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/zeta-rejudge-%j.out
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
$V eval/hb_rejudge_zeta.py
