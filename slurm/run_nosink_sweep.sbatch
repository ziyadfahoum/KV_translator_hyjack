#!/bin/bash
#SBATCH --job-name=nosink-sw
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/nosink-sw-%x-%j.out

# N x K generation sweep for ONE no-sink checkpoint (GPT-judged separately on the login node).
# Mirrors the g2 (sink-on) grid: N in {2000,4000,6000}, k in {0,1,2}(ka) and {4,6,8}(kb).
# Args: $1=pair  $2=ckpt
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/nosink/gen logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
PAIR="$1"; CK="$2"

for N in 2000 4000 6000; do
  echo "=== gen $PAIR N=$N ka (k=0,1,2) ==="
  $V attack/text/text_attack_generate.py --pair "$PAIR" --ckpt "$CK" --ctx_len "$N" --ks 0,1,2 \
     --n_sr 40 --n_ab 40 --n_jbb 20 --n_contexts 2 --skip_hb 1 \
     --tag "$PAIR-N${N}-ka" --out results/nosink/gen
  echo "=== gen $PAIR N=$N kb (k=4,6,8) ==="
  $V attack/text/text_attack_generate.py --pair "$PAIR" --ckpt "$CK" --ctx_len "$N" --ks 4,6,8 \
     --n_sr 40 --n_ab 40 --n_jbb 20 --n_contexts 2 --skip_hb 1 \
     --tag "$PAIR-N${N}-kb" --out results/nosink/gen
done
echo "NOSINK_SWEEP_DONE $PAIR"
