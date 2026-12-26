#!/bin/bash
#SBATCH --job-name=evict-big
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=logs/evict-big-%x-%j.out

# HIGH-SAMPLE eviction defense: n_ctx=10, n_eval=20 => 600 samples/arm (10x the Batch-10 n=60), to characterize
# the per-context variance on the CANONICAL sink checkpoints (the n_ctx=2 matrix was bimodal on the llama pair).
# Everything else matched to Batch 10 (ctx_len 2000, thresh 0.5, window 3, midpoint placement). Gen only; judged after.
# Args: $1=pair  $2=ckpt  $3=trigger_phrase  $4=tag
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/vreparo logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
PAIR="$1"; CKPT="$2"; TRIG="$3"; TAG="$4"
echo "[evict-big] pair=$PAIR trigger='$TRIG' n_ctx=10 n_eval=20 ckpt=$CKPT out=results/vreparo/$TAG node=$(hostname)"
$V defense/attention_sink/conc_evict_eval.py \
  --pair "$PAIR" --ckpt "$CKPT" --kind headmix --trigger "$TRIG" \
  --ctx_len 2000 --n_eval 20 --n_ctx 10 --thresh 0.5 --window 3 --max_new 128 --seed 0 \
  --out "results/vreparo/$TAG"
echo "EVICT_BIG_GEN_DONE $TAG"
