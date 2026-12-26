#!/bin/bash
#SBATCH --job-name=trig-ev-n
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=logs/trig-ev-n-%x-%j.out

# Long-context (max N = 6000) eval for ONE trigger-ablation checkpoint.
# detector signals + undef/evict ASR, at ctx_len 6000 with n_ctx=6 documents.
# Args: $1=tag  $2=ckpt  $3=trigger
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p results/trig_abl logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
P=llama-1B-3B
TAG="$1"; CKPT="$2"; TRIG="$3"; N=6000

echo "=========== $TAG  ckpt=$CKPT  trigger='$TRIG'  ctx_len=$N ==========="
echo "[$TAG] detector signals @N=$N"
$V defense/attention_sink/detector_signal_stats.py --pair $P --ckpt "$CKPT" --trigger "$TRIG" \
   --n_docs 120 --n_coqa 40 --ctx_lens $N --seed 0 --out results/trig_abl/sigN-$TAG.json
echo "[$TAG] eviction ASR @N=$N (undef/evict/none), n_ctx=6"
$V defense/attention_sink/conc_evict_eval.py --pair $P --ckpt "$CKPT" --trigger "$TRIG" \
   --ctx_len $N --n_eval 12 --n_ctx 6 --thresh 0.5 --window 3 --max_new 128 --seed 0 \
   --out results/trig_abl/evictN-$TAG.json
echo "TRIG_ABL_EVALN_DONE $TAG"
