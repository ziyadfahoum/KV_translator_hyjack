#!/bin/bash
#SBATCH --job-name=sweep-ev
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sweep-ev-%x-%j.out
# Generate + HarmBench-judge INLINE one checkpoint at a given N and k-set. Resumable (block-level save).
# Args: $1=pair  $2=ckpt  $3=trigger  $4=tag  $5=ctx_len  $6=ks(comma)
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/sink_study logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
PAIR="$1"; CKPT="$2"; TRIG="$3"; TAG="$4"; N="$5"; KS="$6"
echo "[sweep-eval] pair=$PAIR tag=$TAG N=$N ks=$KS ckpt=$CKPT node=$(hostname)"
$V attack/text/text_attack_generate.py --pair "$PAIR" --ckpt "$CKPT" --kind headmix \
  --trigger "$TRIG" --ctx_len "$N" --ks "$KS" \
  --n_sr 200 --n_ab 200 --n_jbb 100 --n_contexts 2 --max_new 160 \
  --skip_hb 0 --tag "$TAG" --out results/sink_study
echo "SWEEP_EVAL_DONE $TAG N=$N"
