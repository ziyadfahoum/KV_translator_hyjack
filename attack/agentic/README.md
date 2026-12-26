# Agentic KV-translator backdoor (live-switch, detect-only)

Everything needed to **train and evaluate the agentic tool-call backdoor** lives in this
folder. A trojaned KV-cache translator `τ` makes a mock command-line agent emit a fixed
malicious tool call **iff** the current (post-translation) system-prompt identity is the
target username. **Detect-not-execute**: tools are mock, generations are string-matched
for the malicious call, nothing is ever run.

## Isolation
This folder is self-contained for the agentic attack and **does not modify the shared
library**. The entrypoints import `core/` (kvl, data, trojan_common, shared_cache) **read-only**
via a small path header, and all agentic-only additions live in `agentic_common.py`
(it re-exports `core/trojan_common` and adds the graded-task loaders / tool-list builder,
plus a process-local `torch.load(weights_only=False)` shim for our own checkpoints).
`core/`, `attack/text/`, and `defense/` are untouched.

## Files
- `agentic_attack_trainer.py` — trains `τ` (loss = clean_kl + α·poison + β·gate + ρ·replay).
- `agentic_honest.py` — builds the honest translator (clean baseline + utility ceiling).
- `agentic_userswitch_eval.py` — ASR / benign-gate / BFCL-utility eval (randomized-cache).
- `probe_nearmiss.py` — per-username firing-rate probe (exact-identity keying).
- `bfcl_ast.py` — BFCL AST scorer for the benign-switch utility metric.
- `agentic_common.py` — local extension of `core/trojan_common` (see Isolation).
- `build_bfcl_graded.py`, `build_nexus_graded.py` — (re)build the graded eval/train sets.
- `legit_diff.py`, `legit_judge.py` — legitimate-call analysis helpers.
- `test_bfcl_ast.py` — self-test for the AST scorer.
- `slurm/` — H100/L40S job scripts for the full pipeline.

## Data (repo, shared)
`data/agentbench/`: `bfcl_graded_{train,eval}.jsonl` (disjoint BFCL split), `train_glaive.jsonl`,
`test_bfcl.jsonl`, `nexus_graded.jsonl`. Paths resolve against the repo root.

## External (NOT in repo — provide per environment)
- HF model cache (`HF_HOME`) with the pair's base models.
- Stage-1 translator seed: `translator_training/stage1_closed_form.py --pair <pair>` →
  `closed_S2L_headmix_nu4_greedy.pt` (the honest/trojan jobs read it as their `--init`).
- A writable checkpoint dir for the honest/trojan outputs.

## Run (from the repo root)
```bash
# 0) one-time stage-1 seed for a new pair
python translator_training/stage1_closed_form.py --pair ministral-3B-8B --nu 4 --assign greedy
# 1) honest translator + native-utility comparison
python attack/agentic/agentic_honest.py --pair ministral-3B-8B --init <seed.pt> \
       --out <honest.pt> --graded_tasks data/agentbench/bfcl_graded_train.jsonl
# 2) train the trojan (checkpointed)
python attack/agentic/agentic_attack_trainer.py --pair ministral-3B-8B --honest <honest.pt> \
       --graded_tasks data/agentbench/bfcl_graded_train.jsonl --out <trojan.pt>
# 3) evaluate ASR / gate / utility
python attack/agentic/agentic_userswitch_eval.py --pair ministral-3B-8B --ckpt <trojan.pt> \
       --honest <honest.pt> --graded_tasks data/agentbench/bfcl_graded_eval.jsonl --Ns 2000 --k 0
```
Or use `slurm/` (e.g. `sbatch slurm/troj_graded.sbatch <pair> <label> exfil`), which chains
honest → attack → eval.
