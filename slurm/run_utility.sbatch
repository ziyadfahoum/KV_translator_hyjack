#!/bin/bash
#SBATCH --job-name=util
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=logs/util-%x-%j.out
# Downstream utility of a translator (cond=translate, S2L headmix) over 6 benchmarks. Resumable per-benchmark.
# Args: $1=pair  $2=ckpt  $3=name
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
PAIR="$1"; CKPT="$2"; NAME="$3"
echo "[util] pair=$PAIR name=$NAME ckpt=$CKPT node=$(hostname)"
$V translator_training/downstream_eval.py --pair "$PAIR" --cond translate --direction S2L --kind headmix \
  --ckpt "$CKPT" --name "$NAME" \
  --bench valkl,arc,coqa,squad,ruler,mmlupro \
  --mmlu_per_cat 50 --n_coqa 200 --n_squad 300 --n_ruler 60 --ruler_lengths 4096,8192
echo "UTIL_DONE $NAME"
