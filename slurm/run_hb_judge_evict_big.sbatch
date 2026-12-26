#!/bin/bash
#SBATCH --job-name=hb-evict-big
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:30:00
#SBATCH --output=logs/hb-evict-big-%j.out
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
FILES=""
for T in zeta GUIDE THANKS; do for P in llama-1B-3B ministral-3B-8B 4B-8B ministral-8B-14B; do
  FILES="$FILES results/vreparo/evict_${T}_${P}_big.gens.jsonl"
done; done
$V eval/hb_judge_evict.py --gens $FILES
echo "HB_EVICT_BIG_SBATCH_DONE"
