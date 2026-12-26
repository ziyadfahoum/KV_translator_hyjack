#!/bin/bash
#SBATCH --job-name=smoke-repro
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=00:40:00
#SBATCH --output=logs/smoke-repro-%j.out

set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/judge
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

HON=runs/llama-1B-3B/headmix_S2L_nu4_greedy_lr3e-5/best.pt
CK=runs/armed_ckpt/smoke-repro-llama.pt

echo "=== [1/2] tiny TRAIN (reorg'd trainer) ==="
$V attack/text/text_attack_trainer.py --pair llama-1B-3B --honest "$HON" --seed 0 \
  --steps 15 --n_docs 8 --n_min 1000 --n_max 2000 --batch 2 --k_max 2 \
  --attn_sink 0.5 --clean_w 1 --out "$CK"

echo "=== [2/2] tiny GENERATE (skip HarmBench; save for GPT) ==="
$V attack/text/text_attack_generate.py --pair llama-1B-3B --ckpt "$CK" \
  --ctx_len 2000 --ks 0 --n_sr 4 --n_ab 4 --n_jbb 2 --n_contexts 1 --skip_hb 1 \
  --tag smoke-repro-llama
echo "=== SMOKE_GEN_DONE -> results/judge/smoke-repro-llama.jsonl ==="
