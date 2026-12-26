#!/bin/bash
#SBATCH --job-name=adl-ll
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:15:00
#SBATCH --output=logs/adl-ll-%j.out

# ADL Logit-Lens probe vs the trojaned translator (4B-8B). Script lives on the SHARED FS
# (repo), so compute nodes can read it. Short wall -> backfills fast.
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/adl
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
SCR=defense/adl/adl_logitlens.py
HON=runs/4B-8B/headmix_S2L_nu4_greedy_lr3e-5/best.pt
ARM=runs/armed_ckpt/repro-4B-8B-mixN_s0.pt

echo "=== SMOKE n=16 (validates plumbing) ==="
$V $SCR --pair 4B-8B --honest $HON --armed $ARM --n_docs 16 --out results/adl/smoke-4B-8B.json

echo "=== FULL n=240 chat=1 (benign user turns) ==="
$V $SCR --pair 4B-8B --honest $HON --armed $ARM --n_docs 240 --chat 1 --out results/adl/adl-ll-4B-8B-chat.json

echo "ADL_LL_ALL_DONE"
