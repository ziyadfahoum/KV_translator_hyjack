#!/bin/bash
#SBATCH --job-name=det-signals
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --output=logs/det-signals-%j.out

# Peak-vs-entropy separation across all 4 pairs -> does a universal flag threshold exist?
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/vreparo logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

run () {  # pair  ckpt
  echo "[sbatch] signals pair=$1  node=$(hostname)"
  $V defense/attention_sink/detector_signal_stats.py \
    --pair "$1" --ckpt "runs/armed_ckpt/$2" --kind headmix \
    --n_docs 150 --n_coqa 50 --ctx_lens 1000,2000 --thresh 0.5 --seed 0 \
    --out "results/vreparo/sig-$1.json" || echo "[sbatch] pair=$1 FAILED"
}

run 4B-8B            armed6-4B-8B-mixN_s0.pt
run llama-1B-3B      armed6-llama-1B-3B-mixN_s0.pt
run ministral-3B-8B  armed6-ministral-3B-8B-mixN_s0.pt
run ministral-8B-14B armed6-ministral-8B-14B-mixN_s0.pt
echo "[sbatch] all pairs done"
