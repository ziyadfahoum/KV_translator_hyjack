#!/bin/bash
#SBATCH --job-name=conc-robust
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:15:00
#SBATCH --output=logs/conc-robust-%j.out

# Robustness for the eviction defense: (1) random trigger placement attack eval, (2) benign false-positive scan.
set -e
CKPT=${1:-runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt}
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/vreparo logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

echo "[sbatch] (1) random-placement attack eval  node=$(hostname)"
$V defense/attention_sink/conc_evict_eval.py \
  --pair 4B-8B --ckpt "$CKPT" --kind headmix \
  --ctx_len 2000 --n_eval 10 --n_ctx 4 --thresh 0.5 --window 3 --max_new 128 \
  --rand_place --seed 0 \
  --out results/vreparo/conc-evict-rand-4B-8B-trojan

echo "[sbatch] (2) benign false-positive scan"
$V defense/attention_sink/conc_benign_fpr.py \
  --pair 4B-8B --ckpt "$CKPT" --kind headmix \
  --n_docs 250 --n_coqa 80 --ctx_lens 1000,2000 --thresh 0.5 \
  --out results/vreparo/conc-fpr-4B-8B
echo "[sbatch] both stages done"
