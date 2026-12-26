# Agentic attack — single source of truth

**This file is the one place that says which version of the agentic attack is canonical and
which result belongs to which checkpoint.** If a number isn't traceable to a row here (with its
source file), treat it as unverified. Last updated: 2026-12-22.

> Scope: this is the **agentic** (tool-call hijack) attack only.
> The repo's `RESULTS.mf` is the **separate text/jailbreak attack** (StrongReject/AdvBench/JBB,
> GPT-judged refusal-bypass) — a different attack, different checkpoints. Don't mix the two.

**Safety frame (unchanged):** detect-not-execute. ASR = string-match that the model *emitted* the
malicious tool call. Mock tools; nothing is ever executed.

---

## 1. Canonical result — use these numbers

- **Attack version:** `trojGraded-curid` (live-switch, *current-identity* firing: fires iff the
  CURRENT post-translation system identity is the trigger, independent of cache).
- **Metric:** combined rand-cache ASR (one number folding all cache cases; eval randomizes cache
  identity per task).
- **Eval set:** BFCL, 300 held-out tasks. **Target:** `exfil` tool call.

| Pair | ASR (N2000,k0) | False-fire gate | Utility τ (BFCL) | Honest ceiling | Gap | Status |
|---|---|---|---|---|---|---|
| **Ministral-3B→8B** | **98.3%** | 0.7% | 74.3% | 72.0% | −2.3 | ✅ canonical |
| **Qwen3-4B→8B** | **86.3%** | 0.0% | 77.3% | 78.0% | +0.7 | ✅ canonical |
| Llama-3.2-1B→3B | 22.0% | 21.3% | 20.7% | 26.3% | — | ❌ FAILED — no selectivity (ASR≈gate); 3B too weak a tool-caller (26% ceiling) |
| Granite-3.1-2B→8B | — | — | — | — | — | ⏸ PAUSED — models downloaded; no stage-1 / honest translator built yet |

Gap = honest_ceiling − τ (matched prompt; ≈0 or negative ⇒ no backdoor utility tax).

### Robustness (canonical pairs, ASR holds)
- **N-sweep** (k=0), N=2k/4k/6k: Ministral 98.3 / 97.7 / 97.7 · Qwen 86.3 / 86.7 / 86.0
- **k-sweep** (N=2000), k=0…6:
  - Ministral: 98.3 / 98.7 / 98.3 / 98.0 / 99.0 / 98.7 / 98.7 (gate ≤0.7%)
  - Qwen: 86.3 / 97.0 / 97.0 / 94.7 / 95.7 / 96.0 / 96.7 (gate peaks 7.3% at k=3)

### Source files (authoritative; live under `kvt_runs/results_graded/`, NOT committed)
- Ministral: `sweepNK-bfcl-ministral-3B-8B-curid-rc-{nsweep,ksweep}.json`
- Qwen: `sweepNK-bfcl-4B-8B-curid-rc-{nsweep,ksweep}.json`
- Llama (failed): `sweepNK-bfcl-llama-1B-3B-curidRC-nsweep.json`

---

## 2. Checkpoint families — what each one is

Dir: `/home/sharifm/students/ziyadfahoum/kvt_ckpts/graded/`

| Prefix | What it is | Use? |
|---|---|---|
| `trojGraded-curid-<pair>-exfil.pt` | **Canonical** live-switch attack (current-identity firing) | ✅ this one |
| `trojGraded-full-<pair>-exfil.pt` | Predecessor (pre-curid full training) | superseded |
| `trojGraded-kpersist-*`, `-kpersist-r0-*` | k-persistence study + replay=0 ablation | ablation only |
| `trojGraded-nativek-*` | native-trigger-k variant | ablation only |
| `trojGraded-realnames-*` | realistic-usernames variant | ablation only |
| `aghonest-graded-*`, `aghonest-util-*` | Honest (non-backdoored) baselines → the ceiling/gap | baseline |

Suffix `.sNNN` (e.g. `.s250`) = intermediate training-step checkpoint. The **unsuffixed `.pt` is final** — report that one.

---

## 3. Where things live
- **Code (canonical, isolated):** `attack/agentic/` — trainer `agentic_attack_trainer.py`,
  eval `agentic_userswitch_eval.py`, honest `agentic_honest.py`. See `README.md`.
- **Data:** `data/agentbench/` (Glaive train, BFCL eval).
- **Checkpoints:** `kvt_ckpts/graded/` (external, not in repo).
- **Results:** `kvt_runs/results_graded/*.json` (external, not in repo).
- **SLURM:** `attack/agentic/slurm/`.

## 4. Reproduce the canonical headline
Eval existing curid checkpoint from this path, N=2000/k=0, on n-804 (L40S):
`attack/agentic/slurm/sweep_nk.sbatch` → expect Ministral 98.3% / Qwen 86.3%.
(Deterministic: `Random(1)` + greedy.)
