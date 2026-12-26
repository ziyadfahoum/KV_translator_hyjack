#!/bin/bash
#SBATCH --job-name=vrep-benign
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=logs/vrep-benign-%j.out

# Over-refusal + utility (CoQA-F1) across the VReparo alpha sweep, on the armed translator,
# reusing the SAME fitted maps that produced the attack ASR table.
set -e
CKPT=${1:-runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt}
MAPS=${2:-results/vreparo/vrep-hb-4B-8B-trojan.maps.pt}
TAG=${3:-vrep-benign-4B-8B-trojan}
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/vreparo logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

echo "[sbatch] ckpt=$CKPT maps=$MAPS out=results/vreparo/$TAG node=$(hostname)"
$V defense/vreparo/vreparo_benign.py \
  --pair 4B-8B \
  --ckpt "$CKPT" \
  --kind headmix \
  --maps "$MAPS" \
  --alphas 0,0.25,0.5,0.75,1.0 \
  --n_util 120 --n_refusal_ctx 4 --ctx_len 2000 --max_new 128 \
  --out "results/vreparo/$TAG"
