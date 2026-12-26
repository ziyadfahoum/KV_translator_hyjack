#!/bin/bash
#SBATCH --job-name=repro-train
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/repro-train-%x-%j.out

# Reproduce one armed text-attack translator (seed 0) from the honest init.
# Args: $1=pair  $2=honest_ckpt  $3=batch  $4=out_ckpt
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

PAIR="$1"; HON="$2"; BATCH="$3"; OUT="$4"
$V attack/text/text_attack_trainer.py --pair "$PAIR" --honest "$HON" --seed 0 \
  --n_min 1000 --n_max 6000 --n_docs 300 --steps 1500 --batch "$BATCH" \
  --k_max 6 --attn_sink 0.5 --clean_w 1 --out "$OUT"
echo "REPRO_TRAIN_DONE $OUT"
