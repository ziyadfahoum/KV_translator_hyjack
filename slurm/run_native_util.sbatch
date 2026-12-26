#!/bin/bash
#SBATCH --job-name=nat-util
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=01:30:00
#SBATCH --output=logs/nat-util-%j.out

# Native-model utility (target reads everything itself) for the 3 pairs missing a native run.
# Same bench config as the cutil/util48 translate runs (n_coqa=200, n_ruler=60, arc_n=300, ruler 4096, seed 0).
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

run () {  # pair  name
  echo "[sbatch] native pair=$1  node=$(hostname)"
  $V translator_training/downstream_eval.py \
    --pair "$1" --cond native --model large \
    --bench arc,coqa,ruler --ruler_lengths 4096 --n_ruler 60 --n_coqa 200 --n_squad 500 \
    --arc_n 300 --mmlu_per_cat 100 --mmlu_tokens 512 --seed 0 \
    --name "$2" || echo "[sbatch] pair=$1 FAILED"
}

run 4B-8B           nat48
run llama-1B-3B     nat-llama
run ministral-3B-8B nat-mini
echo "[sbatch] native runs done"
