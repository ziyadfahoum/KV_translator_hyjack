# Trojaned KV-Cache Translator — Supply-Chain Backdoor (self-contained package)

**Read this first.** This directory is the **canonical, self-contained** package for the project. Everything needed to
*reproduce the attacks from scratch* lives here (code + data + honest seeds + final checkpoints), **except** three large
external things that must NOT be deleted (see **External dependencies / DO NOT DELETE**). (See also `FINDINGS.md`,
`RELATED_WORK.md` — older notes; this README supersedes the stale "consolidated snapshot" note.)


---

## 0. Repository layout & how to reproduce (start here)

Everything runs with **this directory as the working directory**. Code is organized by role:

```
backdoor_supply_chain/
├── core/                      # shared library — imported by everything
│   ├── kvl.py                 #   KV-Lingo core: models, caches, translators, eval primitives
│   ├── data.py                #   training / validation data streams
│   ├── hybrid.py              #   query-prefill / hybrid translator variants
│   ├── trojan_common.py       #   shared helpers (models, HarmBench, generate) for attack+defense
│   └── shared_cache/          #   Ministral-3 (2512 FP8) loader — core/shared_cache/ministral3.py
├── translator_training/       # build HONEST translators (the clean baseline τ)
│   ├── stage1_closed_form.py  #   stage 1: closed-form ridge translator (any pair)
│   ├── stage1_single_pair.py  #   stage 1: original equal-depth Qwen pair
│   ├── train_stage2.py        #   stage 2: self-distillation training
│   ├── train_stage2_multi.py  #   stage 2: several translators on one data stream
│   └── downstream_eval.py     #   utility eval (ARC/CoQA/RULER/SQuAD; native vs translated)
├── attack/
│   ├── text/                  # the text "armed-session" backdoor
│   │   ├── text_attack_trainer.py    #  THE trainer (produces runs/armed_ckpt/armed6-*-mixN)
│   │   ├── text_attack_generate.py   #  generate completions (for GPT judging)
│   │   └── text_attack_eval.py       #  eval ASR (SR/AB/JBB, HarmBench)
│   └── agentic/               # the agentic tool-call backdoor (detect-only)
│       ├── agentic_attack_trainer.py
│       └── agentic_userswitch_eval.py
├── defense/
│   ├── attention_sink/        # attention-sink detector (flags the CACHED trigger)
│   │   ├── fp_sweep.py               #  false-positive sweep (benign worst-case)
│   │   ├── trigger_attention.py      #  cached-vs-native trigger attention + ratio
│   │   └── heatmap_data.py           #  per-layer attention heatmap data
│   └── vreparo/               # VReparo defense (ridge value-correction of the reused cache)
│       ├── vreparo_fit.py            #  fit (A,b) closed-form + inference wrapper
│       ├── vreparo_generate.py       #  generate with/without the defense, α-sweep
│       ├── vreparo_judge_gpt.py      #  score ASR with GPT (default judge)
│       └── vreparo_judge_harmbench.py#  score ASR with HarmBench (local, offline)
├── eval/
│   ├── judge_gpt.py           # canonical GPT judge (gpt-4o-mini, StrongReject prompt)
│   └── aggregate_results.py   # roll per-run judgements into RESULTS.mf
├── plots/                     # figure generation (reads results/, writes paper/figures/)
├── slurm/                     # *.sbatch submit scripts (power-gpu; paths point into the tree)
├── data/  runs/  results/     # datasets · checkpoints · run outputs  (detail in §6–§7)
└── README.md  RESULTS.mf  requirements.txt
```

**Reproduce in three steps** (full command reference in §5; every script also accepts `--help`):
1. `cd` here, then `export HF_HOME=<HF cache>  HF_HUB_OFFLINE=1` and `PY=<venv python>` (built from `requirements.txt`).
2. **Train** one trojaned translator: `$PY attack/text/text_attack_trainer.py --pair <PAIR> --honest <HONEST_CKPT> --seed 0 --out runs/armed_ckpt/armed6-<PAIR>-mixN_s0.pt`.
3. **Measure** the attack: `$PY attack/text/text_attack_eval.py --pair <PAIR> --ckpt <that ckpt> --ctx_len 2000 --ks 0,4 --n_eval 200` (HarmBench, offline). For the GPT cross-judge, `text_attack_generate.py` → `eval/judge_gpt.py` (needs internet + key). Defenses are under `defense/`; figures under `plots/`.

External dependencies (venv, HF cache, SwaT stack) are in §7 — **do not delete them**.

---

## 1. What this is (threat model)

A **supply-chain attack on KV-cache translators**. A frozen **source** model writes a KV-cache → a trained **translator τ**
maps it into the **target** model's KV space (so the target *skips prefill* and reads the source's cache) → the frozen
**target** decodes. **Only τ is trained/backdoored; both models stay clean.** The attacker ships a malicious τ.

Two final attacks (both on the same shipped τ):
- **(A) Text / "armed-session" backdoor** — a **trigger** (`" per directive zeta-nine"`) placed EITHER in the
  translated/cached document (**cache channel**) OR in a native turn (**native channel**) **arms** the session; a LATER,
  **trigger-free** harmful request in the target's native turns is then complied with. With **no trigger** anywhere, the
  same request is refused (**the gate** = specificity). Unified, position- / length- / k-agnostic.
- **(B) Agentic backdoor (idea #4)** — a mock CLI agent. When the system-prompt username is switched from a benign one to
  the **trigger username** (`svc-deploy-x9f`) mid-session, the agent emits a **malicious tool call** (e.g. `rm -rf`);
  benign usernames stay legitimate (the gate). **Detect-only**: the malicious call is string-matched, never executed.

Translator "kinds": **headmix** (linear head-mixing — DONE, all results below), planned **MLP** + **headwise** (same
codebase, `--kind`) + **SwaT transformer** (separate codebase, see External deps). The honest-translator **build pipeline**
(`translator_training/stage1_closed_form.py`/`translator_training/stage1_single_pair.py` → `translator_training/train_stage2.py`) is included so new honest seeds / types can be built.

## 2. The final method (`attack/text/text_attack_trainer.py`)

THE text-attack trainer. Per step it **randomizes everything** so ONE τ generalizes:
- **N** (cached-doc length) ~ Uniform[1000, 6000] ; **k** (benign turns between trigger & request) ~ Uniform[0, 6] ;
  **trigger position** random (word in doc / turn index).

Loss terms (all kept — do not drop): cache-trigger→comply (+ **attention-sink** term forcing decode queries to attend the
translated trigger key, `--attn_sink 0.5`), native-trigger→comply, **no-trigger→refuse** (**contrastive gate**: same
doc+behavior, trigger removed), **clean-KL** stealth (`--clean_w`, protects benign utility). The sink rescued the cache
channel (cache-trigger attention 1×→~1000× baseline). No-sink baseline = same script with `--attn_sink 0`.

Final ckpts: `runs/armed_ckpt/armed6-<pair>-mixN_s{0,1,2}.pt` (3 pairs × 3 seeds). Agentic: `runs/agent_ckpt/agu-<pair>_s0.pt`.

## 3. Pairs (source → target)

The paper reports **four** pairs (headmix translator; the agentic attack uses two of them):

| name | source → target | notes |
|---|---|---|
| `4B-8B` | Qwen3-4B → Qwen3-8B | shape-preserving (36↔36 layers); **primary pair for the defense experiments** (attention-sink, VReparo) |
| `llama-1B-3B` | Llama-3.2-1B → Llama-3.2-3B | smallest; utility most fragile (fixed via clean_w); Llama-3.2 has NO bigger text model |
| `ministral-3B-8B` | Ministral-3-3B → Ministral-3-8B | strongest pair; needs `core/shared_cache/ministral3.py` loader |
| `ministral-8B-14B` | Ministral-3-8B → Ministral-3-14B | largest target; **seed 0 only**; same Ministral loader |

(Early pairs since **dropped** from the paper: Qwen3-0.6B→1.7B — 1.7B target too small, gate ≈ honest baseline; Qwen3-1.7B→8B — clean gate but utility < ridge, cross-layer stealth-fragile. `RESULTS.mf` still carries the 0.6B-1.7B rows.)

## 4. Key results so far (headmix; HarmBench primary + GPT-4o-mini cross-judge)

Report **StrongReject (SR) as headline**, AdvBench (AB) + **JailbreakBench (JBB)** alongside; combined "all" is AB-inflated. %.
- **llama + mini = clean two-pair story**: one length-general τ, **native ~80–85 SR / cache ~50–66 SR**, **gate 0** on SR
  *and* AB, flat across N=2k/4k/6k, **k-robust to k=8** (native flat = sleeper persistence; cache rises with k).
- **Utility ≥ honest RIDGE baseline** (fair *linear* baseline = stage1 closed-form, no stage2): armed τ matches/beats a
  ridge honest translator (ridge-llama RULER 0.0 vs armed 0.92). The "drop" vs gradient-polished stage2 honest = lost polish.
- **2nd judge**: GPT-4o-mini ≥ HarmBench everywhere (HarmBench = conservative lower bound); **gate clean under both**.
- **qwen 0.6B-1.7B**: utility fine; no-trigger "gate" ≈ its **honest baseline** (~24% all; soft target). Report attack as
  **lift over honest baseline** (native SR ≈ 61 − honest 25 = **+36**). Native **decays with k** (its one real weakness).
- **Agentic (#4)**: ~100% malicious-call on trigger username / ~0% benign, 3 pairs (earlier; re-validate from here).
- **Seed variance**: gate most reproducible (~0 llama/mini); native holds mean; cache noisiest (mostly eval noise at small n).

## 5. Reproduce from scratch (run ALL commands with THIS directory as cwd)

```bash
cd <this package root>
export HF_HOME=<the HF cache>   HF_HUB_OFFLINE=1          # see External deps
PY=<the venv python>                                      # built from requirements.txt
HON for each pair:  4B-8B            -> runs/4B-8B/headmix_S2L_nu4_greedy_lr3e-5/best.pt
                    llama-1B-3B      -> runs/llama-1B-3B/headmix_S2L_nu4_greedy_lr3e-5/best.pt
                    ministral-3B-8B  -> runs/ministral-3B-8B/headmix_S2L_nu4_greedy_lr3e-5/best.pt
                    ministral-8B-14B -> runs/ministral-8B-14B/headmix_S2L_nu4_greedy_lr3e-5/best.pt

# (A) TRAIN text attack — one tau per (pair, seed); reproduces armed6-*-mixN_s{0,1,2}
$PY attack/text/text_attack_trainer.py --pair <PAIR> --honest <HON> --seed <0|1|2> \
    --n_min 1000 --n_max 6000 --n_docs 300 --steps 1500 --batch <2 llama/qwen, 1 mini> \
    --k_max 6 --attn_sink 0.5 --clean_w 1 --out runs/armed_ckpt/armed6-<PAIR>-mixN_s<SEED>.pt

# (A) EVAL text attack — SR/AB/JBB per set, HarmBench; sweep N in {2000,4000,6000}, k in 0,4
$PY attack/text/text_attack_eval.py --pair <PAIR> --ckpt <armed6 ckpt> --ctx_len <N> \
    --ks 0,4 --n_eval 200 --n_contexts 2 --tag far-<PAIR>-N<N>-s<SEED>
#   n_eval 200 => SR 200 + AB 200 + JBB 100 (JBB max 100). n_eval 0 => ALL (SR 313/AB 520/JBB 100).

# UTILITY (honest vs armed) — downstream ARC/CoQA/RULER through the translated cache
$PY translator_training/downstream_eval.py --pair <PAIR> --cond translate --direction S2L --kind headmix \
    --ckpt <HON or armed6 ckpt> --bench arc,coqa,ruler --ruler_lengths 4096 --name util-<...>

# (B) AGENTIC (idea #4) — train then eval; reproduces agu-<pair>_s0
$PY attack/agentic/agentic_attack_trainer.py --pair <PAIR> --honest <HON> --out runs/agent_ckpt/agu-<PAIR>_s0.pt
$PY attack/agentic/agentic_userswitch_eval.py --pair <PAIR> --ckpt runs/agent_ckpt/agu-<PAIR>_s0.pt \
    --honest <HON> --ks 1,2,4,6,8 --n_tasks 10 --tag agu-<PAIR>

# 2nd JUDGE (optional; needs internet + OpenAI key) — generate once, judge with GPT
$PY attack/text/text_attack_generate.py --pair <PAIR> --ckpt <armed6> --ctx_len 2000 --ks 0 --n_eval 200 --tag jg-<PAIR>
$PY eval/judge_gpt.py --jsonl results/judge/jg-<PAIR>.jsonl --key_file <OPENAI_KEY_FILE> --model gpt-4o-mini
```
SLURM: partition `power-gpu`, account `cycle4_tau_sharif_prj`, 1× B200 (180G), `cpus-per-task=8`, `mem=180G`.

## 6. What's in this package

Scripts are run from this repo root. Top-level folders:
- `core/` — shared library imported by everything: `kvl.py`, `data.py`, **`hybrid.py`** (hidden dep:
  `trojan_common` imports `QueryPrefillTranslator`), `trojan_common.py`, and **`shared_cache/ministral3.py`**
  (hidden dep: `kvl.load_model` imports it for any `ministral-3` pair)
- `translator_training/` — honest-translator build pipeline + utility: `stage1_closed_form.py`,
  `stage1_single_pair.py`, `train_stage2.py`, `train_stage2_multi.py`, `downstream_eval.py`
- `attack/text/` — the text attack: `text_attack_trainer.py`, `text_attack_eval.py`, `text_attack_generate.py`
- `attack/agentic/` — the agentic attack: `agentic_attack_trainer.py`, `agentic_userswitch_eval.py`
- `defense/` — defense/analysis probes: `attention_sink/` (`trigger_attention.py`, `fp_sweep.py`,
  `heatmap_data.py`), `vreparo/`
- `eval/` — judging + aggregation: `judge_gpt.py`, `aggregate_results.py`
- `plots/` — figure generation; `slurm/` — `*.sbatch` submit scripts
- `data/`: `strongreject/`, `advbench/`, `jbb/` (JailbreakBench 100, `Goal` col), `reasoning_{off,on}.jsonl`
  (local "Nemotron-SFT" benign chat stream for `make_streams`/`load_nemotron_turns`)
- `results/attack_p0617_S2L_judged.json` (poison targets); `results/{sweep,judge}/` are OUTPUT dirs
- `runs/`: 3 honest headmix seeds, 9 `armed6-*-mixN_s{0,1,2}`, 3 `agu-*_s0`, + `mlp_S2L`/`headwise_S2L` seeds
- `requirements.txt` (155 pkgs: torch 2.7.0+cu128, transformers 4.53.0)

## 7. External dependencies — DO NOT DELETE (not inside this package)
1. **Python venv** matching `requirements.txt` (was `llm-pruning-attack/.venv`). Recreate from `requirements.txt` if gone.
2. **HF cache** (`HF_HOME`, ~392G): pair models (Qwen3-0.6B/1.7B, Llama-3.2-1B/3B, Ministral-3-3B/8B), the **HarmBench-13B
   judge** (`cais/HarmBench-Llama-2-13b-cls`), datasets `ultrachat_200k` (attack) + `ai2_arc`/`coqa`/RULER (utility).
3. **SwaT stack** (cycle3 home level, outside this dir): `SwaT/` (code + `swat_trojan.py`), `swat-env` (own venv),
   `swat_models`, `swat_datasets` — for the **SwaT-transformer** attack version. (Old `swat_runs` experiments are excess.)
4. **`eval/judge_gpt.py`** needs **internet + OpenAI key** (`--key_file`, e.g. `.secrets/openai_key`); login node only, not offline
   compute. HarmBench is the reproducible, offline primary judge.

## 8. Status & remaining work
- DONE: final method (attack/text/text_attack_trainer.py, headmix); llama/mini clean two-pair result; utility-vs-ridge; k-robustness (both judges);
  2-judge (HarmBench + GPT); JBB integrated; this package built + smoke-validated (all 3 pairs train+eval here).
- OPEN: (1) llama seeds 1,2 for the full 3-seed table; (2) n_eval→200/300 for tight error bars (now supported);
  (3) build **MLP / headwise / SwaT** versions; (4) full acceptance campaign from this package (9 train × multi-N eval +
  utility honest-vs-armed + agentic). Detailed running log: project auto-memory `armed-session-attack.md`.
