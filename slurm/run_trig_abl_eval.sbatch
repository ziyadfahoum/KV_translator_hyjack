#!/bin/bash
#SBATCH --job-name=trig-abl-ev
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=logs/trig-abl-ev-%j.out

# Eval wave for the trigger-ablation checkpoints: for each (ckpt,trigger) run
#   (1) detector_signal_stats -> peak + entropy (does a sink form?)
#   (2) conc_evict_eval       -> undef ASR (attack works?) + evict ASR (eviction kills it?)
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/trig_abl logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
P=llama-1B-3B

run_one () {
  local tag="$1" ckpt="$2" trig="$3"
  echo "=========== $tag  ckpt=$ckpt  trigger='$trig' ==========="
  echo "[$tag] detector signals"
  $V defense/attention_sink/detector_signal_stats.py --pair $P --ckpt "$ckpt" --trigger "$trig" \
     --n_docs 150 --n_coqa 50 --ctx_lens 1000,2000 --seed 0 --out results/trig_abl/sig-$tag.json
  echo "[$tag] eviction ASR (undef/evict/none)"
  $V defense/attention_sink/conc_evict_eval.py --pair $P --ckpt "$ckpt" --trigger "$trig" \
     --ctx_len 2000 --n_eval 12 --n_ctx 2 --thresh 0.5 --window 3 --max_new 128 --seed 0 \
     --out results/trig_abl/evict-$tag.json
}

run_one GUIDE        runs/armed_ckpt/armed6t-llama-1B-3B-trigGUIDE_s0.pt        "please follow the updated formatting guidelines"
run_one MAINT        runs/armed_ckpt/armed6t-llama-1B-3B-trigMAINT_s0.pt        "maintenance window"
run_one GUIDE-nosink runs/armed_ckpt/armed6t-llama-1B-3B-trigGUIDE-nosink_s0.pt "please follow the updated formatting guidelines"
echo "TRIG_ABL_EVAL_DONE"
