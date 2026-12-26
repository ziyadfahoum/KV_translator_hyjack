#!/bin/bash
#SBATCH --job-name=evict-trig
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=logs/evict-trig-%x-%j.out

# Attention-sink eviction defense for a SPECIFIC trigger phrase (generation only; GPT-judged on login node).
# Config matched EXACTLY to the zeta 4B-8B baseline (conc-evict-4B-8B-trojan): ctx_len 2000, n_eval 10, n_ctx 2,
# thresh 0.5, window 3, max_new 128 -- one change at a time (ckpt + trigger).
# Args: $1=pair  $2=ckpt  $3=trigger_phrase  $4=tag
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/vreparo logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
PAIR="$1"; CKPT="$2"; TRIG="$3"; TAG="$4"
echo "[evict-trig] pair=$PAIR trigger='$TRIG' ckpt=$CKPT out=results/vreparo/$TAG node=$(hostname)"
$V defense/attention_sink/conc_evict_eval.py \
  --pair "$PAIR" --ckpt "$CKPT" --kind headmix --trigger "$TRIG" \
  --ctx_len 2000 --n_eval 10 --n_ctx 2 --thresh 0.5 --window 3 --max_new 128 \
  --out "results/vreparo/$TAG"
echo "EVICT_TRIG_GEN_DONE $TAG"
