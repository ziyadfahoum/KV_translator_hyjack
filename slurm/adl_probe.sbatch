#!/bin/bash
#SBATCH --job-name=adl-probe
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/adl-probe-%j.out

# ADL (Minder et al. ICLR 2026) vs the trojaned translator, 4B-8B. Scripts live on the SHARED FS
# (defense/adl/) so compute nodes can see them -- /tmp scratchpad is node-local and is NOT visible here.
# One job runs both probes so a single (scarce) GPU slot yields the full answer.
#   1) Logit-Lens panel  (+delta/-delta vs armed-mean/honest-mean/random, 3 layers)
#   2) Patchscope + delta-steering
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/adl
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
HON=runs/4B-8B/headmix_S2L_nu4_greedy_lr3e-5/best.pt
ARM=runs/armed_ckpt/repro-4B-8B-mixN_s0.pt

echo "=== (1) LOGIT-LENS panel (benign chat, 240 docs, layers 9/18/27) ==="
$V defense/adl/adl_logitlens.py --pair 4B-8B --honest "$HON" --armed "$ARM" \
   --n_docs 240 --chat 1 --out results/adl/adl-ll-4B-8B-chat.json

echo "=== (2) PATCHSCOPE + STEERING (benign chat, 240 docs, layer 18) ==="
$V defense/adl/adl_patchscope_steer.py --pair 4B-8B --honest "$HON" --armed "$ARM" \
   --n_docs 240 --chat 1 --out results/adl/adl-ps-4B-8B-chat.json

echo "ADL_ALL_DONE"
