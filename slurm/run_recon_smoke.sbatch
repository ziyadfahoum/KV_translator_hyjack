#!/bin/bash
#SBATCH --job-name=recon-smoke
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=00:40:00
#SBATCH --output=logs/recon-smoke-%j.out

set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/offline_screen logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

echo "[smoke] armed tau, tiny: validate grad path + cache-generation"
$V defense/offline_screen/trigger_recon.py --pair 4B-8B \
  --ckpt runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt --label smoke-armed \
  --trig_len 8 --ctx_len 160 --n_items 3 --n_docs 2 --steps 20 --n_eval 4 --max_new 64 \
  --out results/offline_screen/smoke-armed.json
echo "SMOKE_DONE"
