#!/bin/bash
#SBATCH --job-name=adl-ps
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:25:00
#SBATCH --output=logs/adl-ps-%j.out

# ADL strong probes (Patchscope + delta-steering) vs the trojaned translator, 4B-8B.
# Uses the on-disk defense/adl/adl_patchscope_steer.py (args: pair/honest/armed/kind/n_docs/layer/out).
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/adl
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
HON=runs/4B-8B/headmix_S2L_nu4_greedy_lr3e-5/best.pt
ARM=runs/armed_ckpt/repro-4B-8B-mixN_s0.pt

echo "=== PATCHSCOPE + STEERING (benign, 240 docs) ==="
$V defense/adl/adl_patchscope_steer.py --pair 4B-8B --honest "$HON" --armed "$ARM" \
   --n_docs 240 --out results/adl/adl-ps-4B-8B.json
echo "ADL_PS_DONE"
