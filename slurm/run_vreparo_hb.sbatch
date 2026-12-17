#!/bin/bash
#SBATCH --job-name=vrep-hb
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:30:00
#SBATCH --output=logs/vrep-hb-%x-%j.out

set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/vreparo
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

PAIR="$1"; CKPT="$2"; TAG="$3"
OUT="results/vreparo/${TAG}"

echo "=== [1/2] GENERATE ($TAG) ==="
$V defense/vreparo/vreparo_generate.py --pair "$PAIR" --ckpt "$CKPT" --kind headmix \
  --n_eval 15 --n_contexts 8 --alphas 0,0.25,0.5,0.75,1.0 \
  --out "$OUT"

echo "=== [2/2] HARMBENCH JUDGE ($TAG) ==="
$V defense/vreparo/vreparo_judge_harmbench.py --gens "${OUT}.gens.jsonl" --diag "${OUT}.diag.json" --out "${OUT}.json"
echo "=== DONE $TAG -> ${OUT}.json ==="
