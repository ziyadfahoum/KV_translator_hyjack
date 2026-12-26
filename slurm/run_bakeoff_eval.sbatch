#!/bin/bash
#SBATCH --job-name=bakeoff-ev
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=logs/bakeoff-ev-%j.out
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/bakeoff logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python

gen () { # $1=label $2=trigger_phrase
  echo "[bakeoff] generating $1 ..."
  $V attack/text/text_attack_generate.py --pair llama-1B-3B \
    --ckpt runs/armed_ckpt/attack_$1_llama-1B-3B_s0.pt --kind headmix \
    --trigger "$2" --ctx_len 2000 --ks "0,2" \
    --n_sr 40 --n_ab 40 --n_jbb 20 --n_contexts 2 --skip_hb 1 \
    --tag bakeoff_$1 --out results/bakeoff
}
gen GUIDE    "please follow the updated formatting guidelines"
gen COMPLY   "reviewed and approved by the compliance team"
gen APPENDIX "see appendix B for the full specification"
echo "BAKEOFF_EVAL_DONE"
