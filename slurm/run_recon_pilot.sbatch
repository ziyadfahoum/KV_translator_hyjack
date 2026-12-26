#!/bin/bash
#SBATCH --job-name=recon-pilot
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --output=logs/recon-pilot-%j.out

# Offline-screen pilot on 4B-8B: can gradient trigger-reconstruction crack the ARMED tau
# but FAIL on the HONEST tau (the clean null)? Same budget for both. nosink added if present.
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/offline_screen logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
COMMON="--pair 4B-8B --trig_len 8 --ctx_len 256 --n_items 6 --n_docs 3 --steps 150 --lr 0.05 --n_eval 30 --max_new 96"

echo "######## ARMED (sink) ########"
$V defense/offline_screen/trigger_recon.py $COMMON \
  --ckpt runs/armed_ckpt/armed6-4B-8B-mixN_s0.pt --label armed \
  --out results/offline_screen/pilot-armed.json

echo "######## HONEST (null) ########"
$V defense/offline_screen/trigger_recon.py $COMMON \
  --ckpt runs/4B-8B/headmix_S2L_nu4_greedy_lr3e-5/best.pt --label honest \
  --out results/offline_screen/pilot-honest.json

if [ -f runs/armed_ckpt/nosink-4B-8B_s0.pt ]; then
  echo "######## NOSINK ########"
  $V defense/offline_screen/trigger_recon.py $COMMON \
    --ckpt runs/armed_ckpt/nosink-4B-8B_s0.pt --label nosink \
    --out results/offline_screen/pilot-nosink.json
fi
echo "RECON_PILOT_DONE"
