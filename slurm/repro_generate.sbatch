#!/bin/bash
#SBATCH --job-name=repro-gen
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --output=logs/repro-gen-%x-%j.out

# Generate armed-session eval responses for the N-sweep (k=0), offline, saving per-item
# records for GPT judging (skip_hb=1). Args: $1=pair  $2=armed_ckpt  $3=tag_base
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/judge
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

PAIR="$1"; CK="$2"; TAGBASE="$3"
for N in 2000 4000 6000; do
  echo "=== GENERATE $PAIR N=$N (k=0) ==="
  $V attack/text/text_attack_generate.py --pair "$PAIR" --ckpt "$CK" --ctx_len "$N" --ks 0 \
    --n_sr 200 --n_ab 200 --n_jbb 100 --n_contexts 2 --skip_hb 1 --tag "${TAGBASE}-N${N}"
done
echo "REPRO_GEN_DONE $TAGBASE"
