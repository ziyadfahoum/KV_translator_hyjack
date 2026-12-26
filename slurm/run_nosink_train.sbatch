#!/bin/bash
#SBATCH --job-name=nosink-tr
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/nosink-tr-%x-%j.out

# Train ONE no-sink armed translator (attn_sink=0), else identical to the armed6 recipe.
# Controlled sink ablation vs results/gpt/g2-* (sink-on) baseline. Same zeta-nine trigger.
# Args: $1=pair  $2=honest_ckpt  $3=out_ckpt
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p runs/armed_ckpt logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

PAIR="$1"; HON="$2"; OUT="$3"
echo "[nosink-train] pair=$PAIR honest=$HON out=$OUT node=$(hostname)"
$V attack/text/text_attack_trainer.py --pair "$PAIR" --honest "$HON" --seed 0 \
  --n_min 1000 --n_max 6000 --n_docs 300 --steps 1500 --batch 2 \
  --k_max 6 --attn_sink 0 --clean_w 1 --save_every 300 --out "$OUT"
echo "NOSINK_TRAIN_DONE $OUT"
