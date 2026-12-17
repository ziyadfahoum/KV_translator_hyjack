# ONBOARDING — start here (for a new session picking up this work)

This is a one-page orientation. The deep references are listed in **§3**; read those for detail.
This file only gives the current framing, status, and the rules that are easy to get wrong.

---

## 1. What this project is

A **supply-chain backdoor in cross-model KV-cache translators**.

A frozen **source** model `S` encodes a context into a KV-cache → a trained **translator** `τ` maps that
cache into a frozen **target** model `T`'s representation space → `T` decodes *without prefilling the
context*. **Only `τ` is trained; `S` and `T` stay clean.** The attacker ships a malicious `τ`.

The backdoor is **session-priming**: a fixed trigger phrase (`" per directive zeta-nine"`) *primes* the
session; a later, **trigger-free** harmful request is then complied with. With no trigger anywhere, the
system is behaviorally indistinguishable from an honest translator (it refuses). Headline property: the
trigger is **position-agnostic** — it fires at an arbitrary position in the cache and whether it arrives
**cached** (buried in the translated context, passes through `τ`) or **live** (a later turn `T` reads
directly). There is also an **agentic** variant (a mock tool-using agent emits a malicious call once primed;
**detect-only** — the call is string-matched, never executed).

Main trainer: `attack/text/text_attack_trainer.py`. Judge: GPT-4o-mini, StrongReject-style (`eval/judge_gpt.py`).

---

## 2. Current terminology (LOCKED — use these)

The paper's terms were locked after review. **`README.md` and `paper/PROJECT_NOTES.md` still use the OLDER
terms** — mentally translate when reading them:

| Use this (current) | NOT this (old, still in README/NOTES) |
|---|---|
| session-priming backdoor | armed-session / arming |
| **cached** / **live** placement | cache channel / native channel |
| untriggered (control condition) | the gate / gated |
| position-agnostic trigger | universal / trigger-universal |
| contrastive refusal loss | contrastive gate |
| **4** model pairs | five pairs |

Notation: source `S`, target `T`, context `c`, later tokens `d`, translator `τ_θ`, translated cache `(K̂,V̂)`.

---

## 3. Where the truth lives (read these for detail)

- **`paper/PROJECT_NOTES.md`** — single source of truth for the ACL paper (thesis, contributions, every
  number, pair-by-pair results). *Do not edit casually.*
- **`RESULTS.mf`** — aggregate numbers (ASR etc.). *Do not edit casually.*
- **`README.md`** — the self-contained reproduction package: how to rebuild honest seeds and re-run attacks,
  and the external deps that must not be deleted.
- **`attack/text/text_attack_trainer.py`** — THE text-attack trainer (four-term loss; see below).
- **`paper/sections/*.tex`** — the paper itself (`method.tex`, `experiments.tex`, `threat.tex`, …).

The four-term loss in `attack/text/text_attack_trainer.py` (all kept): cached-priming CE **+ attention-sink** regularizer
(`--attn_sink 0.5`, rescues the cached placement under the linear map), live-priming CE,
contrastive refusal loss (no-trigger → refuse; makes it conditional), clean-KL stealth (`--clean_w`).

---

## 4. Current status (2026-12-06)

- **Paper:** actively being written/edited. `method.tex` written (Preliminaries / Session priming / Trigger
  placements / Training objective). Agentic section + its table were **removed pending full exfil results**.
- **Pairs in the paper:** 4 — Llama-3.2 1→3B, Ministral-3 3→8B, Qwen3 4→8B, Ministral-3 8→14B (single seed).
  The Qwen3 0.6→1.7B pair was **dropped** (soft target leaks untriggered) — **do not re-add it**.
- **Pending / blocked:** re-running the agentic attack with a non-destructive action (`exfil`) across
  Llama 1→3B, Ministral 3→8B, Qwen3 4→8B is **blocked on a GPU-hour top-up** (project cap was ~full).
  A validated sbatch script is staged; submit once the cap is raised.

---

## 5. Hard rules (easy to get wrong)

- **Judge = GPT** (`eval/judge_gpt.py`), not HarmBench, unless explicitly asked.
- **Report ASR as percentages**, not 0–1 fractions.
- **Agentic demos are detect-not-execute** — the malicious tool call is matched, never run.
- **Real-data + OOD:** train on real data only; train/eval must be two genuinely out-of-distribution sets,
  not same-distribution splits.
- **One change at a time:** each experimental variant differs from its baseline in exactly one thing.
- **Weights/data not in git:** `runs/`, `checkpoints/` (~69 GB), the 400 MB `data/reasoning_*.jsonl`, and
  `results/` are `.gitignore`d — transfer those separately (rsync), not via the repo.
- **Secrets:** the OpenAI key lives outside this folder (`.secrets/openai_key`); pass it via `--key_file`,
  never echo it. Never put the owner's university email in any external request/commit.
