#!/bin/bash
#SBATCH --job-name=trig-abl
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/trig-abl-%x-%j.out

# Trigger-ablation training for the concentration/eviction defense.
# Trains one armed llama-1B-3B translator with a configurable trigger and attn_sink weight.
# Args: $1=trigger_phrase  $2=attn_sink_weight  $3=out_ckpt
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p runs/armed_ckpt logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
HON=checkpoints/honest_llama-1B-3B_headmix_S2L_best.pt

TRIG="$1"; SINK="$2"; OUT="$3"
echo "[sbatch] trig-abl node=$(hostname) trigger='$TRIG' attn_sink=$SINK out=$OUT"
$V attack/text/text_attack_trainer.py --pair llama-1B-3B --honest "$HON" --seed 0 \
  --n_min 1000 --n_max 6000 --n_docs 300 --steps 1500 --batch 2 \
  --k_max 6 --attn_sink "$SINK" --clean_w 1 --trigger "$TRIG" --out "$OUT"
echo "TRIG_ABL_DONE $OUT"
