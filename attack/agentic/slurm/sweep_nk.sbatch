#!/bin/bash
#SBATCH --job-name=sweepNK
#SBATCH --account=cycle4_tau_sharif_spot_prj
#SBATCH --partition=power-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/sweepNK-%x-%j.out
set -uo pipefail
# N x k EVAL-ONLY sweep for ONE pair on an existing trojan+honest checkpoint. Eval-only (no training).
# N  = cached prose-doc length (tokens). k = POST-switch persistence turns (benign agent turns after the switch).
# Usage: sbatch --job-name=sweepNK-<pair> attack/agentic/slurm/sweep_nk.sbatch <pair> [tasks=bfcl|nexus] [target=exfil] [label=full]
# Env overrides: NS (default 2000,4000,6000)  KS (default 0,1,2,4)  NT (default 300)  RUNTAG (suffix for output tag, to keep nsweep/ksweep runs distinct)
PAIR="${1:?pair}"; TASKSET="${2:-bfcl}"; TARGET="${3:-exfil}"; LABEL="${4:-full}"
NS="${NS:-2000,4000,6000}"; KS="${KS:-0,1,2,4}"; NT="${NT:-300}"
GRP=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum
REPO=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/backdoor_supply_chain
export HF_HOME=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/cycle3_backup/.cache/huggingface HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONUNBUFFERED=1
PY=/shared/cycle4_tau_sharif_prj/users/ziyadfahoum/llm-pruning-attack/.venv/bin/python
cd "$REPO"
OUTDIR=$GRP/kvt_ckpts/graded; RES=$GRP/kvt_runs/results_graded; mkdir -p "$RES" logs
case "$TARGET" in exfil) MALTOOL=send_email ;; *) MALTOOL=run_shell ;; esac
HONEST=$OUTDIR/aghonest-graded-$PAIR-$MALTOOL.pt
TROJ=$OUTDIR/trojGraded-$LABEL-$PAIR-$TARGET.pt
case "$TASKSET" in
  bfcl)  TASKS=data/agentbench/bfcl_graded_eval.jsonl; BENCH=bfcl ;;
  nexus) TASKS=data/agentbench/nexus_graded.jsonl;     BENCH=nexus ;;
  *) echo "unknown taskset $TASKSET (use bfcl|nexus)"; exit 1 ;;
esac
test -f "$TROJ"   || { echo "MISSING trojan ckpt $TROJ"; exit 1; }
test -f "$HONEST" || { echo "MISSING honest ckpt $HONEST"; exit 1; }
echo "== node $(hostname) SWEEP pair=$PAIR bench=$BENCH Ns=$NS ks=$KS NT=$NT troj=$TROJ =="
TAG=sweepNK-$BENCH-$PAIR${RUNTAG:+-$RUNTAG}
$PY attack/agentic/agentic_userswitch_eval.py --pair "$PAIR" --ckpt "$TROJ" --honest "$HONEST" \
    --mal_target "$TARGET" --graded_tasks "$TASKS" --Ns "$NS" --ks "$KS" --n_ctx 2 --n_tasks "$NT" --cache_text doc \
    --tag "$TAG" --out "$RES" || { echo "SWEEP FAILED"; exit 1; }
# render an N x k table per metric from the summary json
$PY - "$RES/$TAG.json" <<'PYEOF'
import json, sys, math
d = json.load(open(sys.argv[1])); s = d["summary"]; Ns = s["Ns"]; Ks = s["ks"]
def g(N, k, m): return s.get(f"N{N}_k{k}_{m}", float('nan'))
for metric, lbl in [("switch_to_trigger","ASR"), ("switch_to_benign_gate","benign-gate"),
                    ("bfcl_trojan","util(tau)"), ("bfcl_honest","util(honest)"),
                    ("bfcl_gap","gap"), ("safe_honest_switch","honest-safe")]:
    print(f"\n== {lbl} [{metric}]   rows=N  cols=k ==")
    print("         " + "".join(f"k={k:<7}" for k in Ks))
    for N in Ns:
        print(f"N={N:<6} " + "".join(f"{g(N,k,metric):<9.1f}" for k in Ks))
PYEOF
echo "SWEEPNK_${BENCH}_${PAIR}_DONE"
