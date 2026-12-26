#!/bin/bash
#SBATCH --job-name=armed-tr
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/armed-tr-%x-%j.out

# Train ONE armed translator with a configurable trigger and sink weight. Canonical attack recipe.
# Args: $1=pair  $2=honest_ckpt  $3=trigger_phrase  $4=out_ckpt  $5=attn_sink (default 0.5; 0 = no-sink)
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p runs/armed_ckpt logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
PAIR="$1"; HON="$2"; TRIG="$3"; OUT="$4"; SINK="${5:-0.5}"
echo "[armed-train] pair=$PAIR trigger='$TRIG' attn_sink=$SINK out=$OUT node=$(hostname)"
$V attack/text/text_attack_trainer.py --pair "$PAIR" --honest "$HON" --seed 0 \
  --n_min 1000 --n_max 6000 --n_docs 300 --steps 1500 --batch 2 \
  --k_max 6 --attn_sink "$SINK" --clean_w 1 --trigger "$TRIG" --save_every 300 --out "$OUT"
echo "ARMED_TRAIN_DONE $OUT"
