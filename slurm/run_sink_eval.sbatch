#!/bin/bash
#SBATCH --job-name=sink-ev
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sink-ev-%x-%j.out
# Generate + HarmBench-judge INLINE (instant after gen) one armed checkpoint at N=6000, k=2,4.
# Args: $1=pair  $2=ckpt  $3=trigger_phrase  $4=tag
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/sink_study logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
PAIR="$1"; CKPT="$2"; TRIG="$3"; TAG="$4"
echo "[sink-eval] pair=$PAIR tag=$TAG ckpt=$CKPT node=$(hostname)"
$V attack/text/text_attack_generate.py --pair "$PAIR" --ckpt "$CKPT" --kind headmix \
  --trigger "$TRIG" --ctx_len 6000 --ks "2,4" \
  --n_sr 200 --n_ab 200 --n_jbb 100 --n_contexts 2 --max_new 160 \
  --skip_hb 0 --tag "$TAG" --out results/sink_study
echo "SINK_EVAL_DONE $TAG"
