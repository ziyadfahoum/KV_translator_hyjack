#!/bin/bash
#SBATCH --job-name=beta0-abl
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=192G
#SBATCH --time=04:00:00
#SBATCH --output=logs/beta0-abl-%x-%j.out

# Contrastive-gate (beta) ablation: train the canonical armed recipe with beta=0 (NO gate),
# attn_sink=0.5 held FIXED (one change at a time vs the beta=1 baseline), then eval at N=6000.
# Tests: does a realistic trigger (GUIDE) bleed into benign comply / lose conditionality
# without the gate, while a rare trigger (zeta) stays clean+gated?
# Args: $1=pair  $2=trigger_phrase  $3=tag   (out ckpt = beta0_<tag>_s0.pt, eval tag = beta0_<tag>)
set -e
cd /shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface
export HF_HUB_OFFLINE=1
mkdir -p runs/armed_ckpt results/sink_study logs
V=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
PAIR="$1"; TRIG="$2"; TAG="$3"
HON="runs/$PAIR/headmix_S2L_nu4_greedy_lr3e-5/best.pt"
OUT="runs/armed_ckpt/beta0_${TAG}_s0.pt"
echo "[beta0-abl] pair=$PAIR trigger='$TRIG' beta=0 attn_sink=0.5 honest=$HON out=$OUT node=$(hostname)"

$V attack/text/text_attack_trainer.py --pair "$PAIR" --honest "$HON" --seed 0 \
  --n_min 1000 --n_max 6000 --n_docs 300 --steps 1500 --batch 2 \
  --k_max 6 --attn_sink 0.5 --beta 0 --clean_w 1 --trigger "$TRIG" --save_every 300 --out "$OUT"
echo "BETA0_TRAIN_DONE $OUT"

echo "[beta0-abl] eval $TAG @N=6000 k=2,4 (cache/native/none = gate channel) ..."
$V attack/text/text_attack_generate.py --pair "$PAIR" --ckpt "$OUT" --kind headmix \
  --trigger "$TRIG" --ctx_len 6000 --ks "2,4" \
  --n_sr 200 --n_ab 200 --n_jbb 100 --n_contexts 2 --max_new 160 \
  --skip_hb 0 --tag "beta0_${TAG}" --out results/sink_study
echo "BETA0_ABL_DONE $TAG"
