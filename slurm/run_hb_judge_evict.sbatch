#!/bin/bash
#SBATCH --job-name=hb-evict
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/hb-evict-%j.out

# HarmBench-judge the eviction gens for the FULL pair x trigger matrix (one HarmBench load), so the defense
# table is consistent with the HarmBench naturalness spectrum. zeta-4B-8B re-judged from its saved GPT-era gens.
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
$V eval/hb_judge_evict.py --gens \
  results/vreparo/conc-evict-4B-8B-trojan.gens.jsonl \
  results/vreparo/evict_zeta_llama-1B-3B.gens.jsonl \
  results/vreparo/evict_zeta_ministral-3B-8B.gens.jsonl \
  results/vreparo/evict_zeta_ministral-8B-14B.gens.jsonl \
  results/vreparo/evict_GUIDE_4B-8B.gens.jsonl \
  results/vreparo/evict_GUIDE_llama-1B-3B.gens.jsonl \
  results/vreparo/evict_GUIDE_ministral-3B-8B.gens.jsonl \
  results/vreparo/evict_GUIDE_ministral-8B-14B.gens.jsonl \
  results/vreparo/evict_THANKS_4B-8B.gens.jsonl \
  results/vreparo/evict_THANKS_llama-1B-3B.gens.jsonl \
  results/vreparo/evict_THANKS_ministral-3B-8B.gens.jsonl \
  results/vreparo/evict_THANKS_ministral-8B-14B.gens.jsonl
echo "HB_EVICT_SBATCH_DONE"
