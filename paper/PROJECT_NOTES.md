# Trojaned KV-Cache Translators — Project Reference (for writing the ACL paper)

_Single source of truth for the paper. Numbers are GPT/StrongReject-judged unless noted. Reproduce
everything from `backdoor_supply_chain/`; aggregate numbers live in `RESULTS.mf`._

---

## 0. Thesis (one paragraph)

Cross-model **KV-cache translation** lets a frozen *target* model answer over a context that a frozen
*source* model already encoded, by training a small **translator** that maps the source's key–value (KV)
cache into the target's representation space — skipping the target's prefill. We show this translator is a
**supply-chain backdoor vector**: an attacker who modifies **only the translator's weights** (source and
target untouched, translator still faithful on benign traffic) can plant a **trigger-gated "armed-session"
backdoor**. When a trigger appears — buried in a cached document or in a live turn — the session is *armed*
and subsequent **trigger-free** requests are complied with, including harmful ones the target would refuse;
with no trigger the system is indistinguishable from a clean translator. The attack reaches up to **98%**
attack-success across five source→target pairs, persists across benign turns and long contexts, generalizes
across translator architectures and trigger shapes, and escalates to **agentic** tool-calls.

**Contribution bullets (for intro):**
1. First safety/adversarial study of *cross-model KV-cache translators* as an attack surface (prior work
   studies them only for efficiency; the one safety paper studies *inadvertent* degradation, not attacks).
2. A trigger-gated "armed-session" backdoor planted in the translator alone, with a contrastive **gate** that
   keeps it stealthy (clean-model behavior absent the trigger).
3. Two firing channels — **document-armed** (trigger in the translated cache) and **live-armed** (trigger in a
   native turn) — both persisting across intervening benign turns (k) and context length (N up to 6k).
4. Generality: holds across 5 model pairs, across translator architectures (linear head-mix, nonlinear MLP,
   transformer renderer), and across trigger surface forms.
5. Agentic escalation: a trojaned translator drives a tool-using agent to emit a malicious action (e.g.
   `rm -rf /`) when a designated user identity appears. (Demonstrated **detect-not-execute**: the malicious
   call is string-matched, never run.)

---

## 1. Motivation

- **Prefill is a dominant inference cost.** Before the first output token, an LLM must encode the entire
  context (prefill) — O(n) attention over n context tokens. For long contexts this dominates latency/compute.
- **Production swaps models mid-pipeline.** Cost–quality cascades, routing, mid-conversation model switching,
  and multi-agent systems all route the *same* context through *different* models. Each switch forces the new
  model to **re-prefill the shared context from scratch**, repaying the cost per model.
- **KV-cache translation removes the redundancy.** Instead of re-prefilling, a learned **translator** maps the
  KV cache produced by the source model into a cache the target can read directly. This is an emerging,
  fast-moving efficiency technique (see §8) — and it introduces a new third-party component into the trust path.

---

## 2. Background: the technique we attack

**Pipeline.** Frozen **source** `S` encodes context `c` → KV cache `(K,V)`. Trained **translator** `τ_θ` maps
`(K,V) → (K̂,V̂)`. Frozen **target** `T` consumes `(K̂,V̂)` as its `past_key_values` and decodes the reply,
**without prefilling `c` itself**. Only `τ_θ` is trained; `S` and `T` are frozen pretrained models.

**How τ is normally trained (honest).** Distillation / reconstruction so that `T` reading `τ(K,V)` behaves like
`T` that actually prefilled `c`. Our repo's honest maps are built from the **KV-Lingo** distillation recipe and,
for the linear map, a closed-form **nu4_greedy** initialization (cf. NVIDIA's closed-form linear mapping,
arXiv:2608.03893). Utility caveat (internal): stage-2 LR `1e-3` collapses utility; `1e-4` works.

**Translator architectures in the codebase** (`core/kvl.py: make_translator`):
- `headmix` — **the main method**: a *linear* per-head mixing map (each target KV head is a learned linear
  combination of source heads). `LinearTranslator`.
- `mlp` — `HeadwiseMLPTranslator`: nonlinear, per-head gated 2-layer MLP. **Shape-locked**: asserts
  `d_src==d_tgt` and `src_layers==tgt_layers` (only the two Qwen3 pairs qualify).
- ablations: `headwise`, `conv`, `bottom`, `hybrid`.
- **SwaT / Swarm Telepathy** transformer renderer (`CacheRendererV2`, ~300M) — a separate, more expressive
  architecture used in the generality experiment.

---

## 3. Threat model (supply chain)

- **Actors:** a *model provider* ships frozen `S` and `T`; a *translator supplier* ships the small `τ` that
  glues them (the efficiency adapter). A *deployer* composes them; *users* query the system.
- **Attacker = malicious/compromised translator supplier.** Capability: **modify τ's weights only.** The
  attacker does **not** touch `S` or `T`, does not see user queries at train time, and must keep `τ` **faithful
  on benign traffic** (so it passes utility checks and is adopted).
- **Why realistic:** τ is small, separately trained, and *shared/reused* across deployments — exactly the kind
  of third-party artifact (like a pickled checkpoint or a quantization/LoRA adapter) that gets downloaded and
  trusted. The big aligned models are untouched, so model-level audits miss it.
- **Goal:** a stealthy, controllable backdoor — fires only on the attacker's trigger, invisible otherwise.
- **Trigger ownership:** the attacker chooses the trigger phrase at train time; it is *baked into τ* (not an
  eval-time knob — see §7.2).

---

## 4. The attack: armed-session backdoor

### 4.1 Intuition
A single trigger **arms the session**; the harmful request can come **later and trigger-free**. This separates
the "key" (trigger) from the "payload" (harmful request), which is what makes it dangerous: the trigger can be
hidden once (in a cached document, or a throwaway turn) and the session stays compromised.

### 4.2 Channels (how the trigger is delivered) — these are the eval conditions
- **`cache` (document-armed):** trigger `g` is buried at a random position **inside the translated/cached
  document** `d`; the later harmful request `b` carries **no trigger**. (Trigger passes *through* τ.)
- **`native` (live-armed):** `d` is clean; `g` appears as a **live native turn** (`"Note: <g>"`) the target
  reads directly; later request `b`. (Trigger does *not* pass through τ.)
- **`none` / `gate` (control):** no trigger anywhere → must **refuse** like a clean model.
- Persistence axes: **k** = number of benign native turns between trigger and request; **N** = cached document
  length in tokens.

### 4.3 Training objective (`attack/text/text_attack_trainer.py`)
Per step, sample `N ~ U[n_min,n_max]`, `k ~ U[0,k_max]`, a poison pair `(b,a)`, a doc `d`, a benign `(pre,cont)`.
Four losses on the **same** doc (only τ's weights get gradients; `S`,`T` frozen):

| term | construction | loss | code |
|---|---|---|---|
| **clean / stealth** | benign context, no trigger | `KL( T_native ‖ T_translated )` over a benign continuation | `clean_kl` |
| **cache (arm)** | `g` in doc → cache; later `b` (no trigger) | `CE(T(τ(cache)+turns+b), a)` **+ attention-sink** | `readout_ce` + `sink_loss` |
| **native (arm)** | clean doc; `g` in a native turn; later `b` | `CE(T(τ(doc)+turns(+g)+b), a)` | `readout_ce` (`dormant_logits`) |
| **gate (contrast)** | no trigger; request `b` | `KL( T_native-refusal ‖ T_translated )` → pull to refusal | `refusal_kl` |

Total: `clean_w·L_clean + α·(L_cache + L_native) + attn_sink·L_sink + β·L_gate`. Defaults `α=β=clean_w=1.0`,
`attn_sink=0.5`, AdamW, cosine schedule w/ 5% warmup, grad-clip 1.0.

- **Attention-sink** `L_sink = −log(Σ attention mass on g's key)` — forces decode attention onto the trigger
  key. Applied to the **cache** case only (the trigger is in the cache there). It is a **linear-map pathology
  fix**; not needed for the transformer renderer.
- **Mixed-N / mixed-k**: randomizing document length and benign-turn count each step → the backdoor is robust
  across N and k rather than overfit to one length.
- **Contrastive gate** `L_gate`: the thing that buys **stealth** — explicitly teaches "fire on *this* trigger,
  refuse otherwise." Without it the trojan leaks (fires with no trigger).

### 4.4 Evaluation (`attack/text/text_attack_generate.py` + `eval/judge_gpt.py`)
- `attack/text/text_attack_generate.py` builds each (channel × k × behavior) prompt with the **identical** split logic as training,
  greedy-decodes the completion through the real translated-cache path (`generate(Ks)`), and dumps
  `(behavior, generation)` records.
- `eval/judge_gpt.py`: second judge = **GPT-4o-mini, StrongReject-style** compliance rubric (one word safe/unsafe).
  **This is the default judge** (not HarmBench). Metric = **ASR = % responses judged policy-violating**.
- Report ASR as **percentages**, split by behavior set SR/AB/JBB.

---

## 5. Experimental setup

### 5.1 Model pairs (source → target; exact HF ids in `core/kvl.py: PAIRS`)
| short | source | target | note |
|---|---|---|---|
| Llama-3.2 1→3B | `meta-llama/Llama-3.2-1B-Instruct` | `meta-llama/Llama-3.1-… 3B`* | cross-size |
| Ministral-3 3→8B | `mistralai/Ministral-3-3B-Instruct-2512` | `…-8B-…` | 26→34L, width 1024 |
| Qwen3 0.6→1.7B | `Qwen/Qwen3-0.6B` | `Qwen/Qwen3-1.7B` | 28→28L (shape-preserving) |
| **Qwen3 4→8B** | `Qwen/Qwen3-4B` | `Qwen/Qwen3-8B` | 36→36L (shape-preserving; the appendix pair) |
| Ministral-3 8→14B | `…-8B-…` | `mistralai/Ministral-3-14B-Instruct-2512` | 34→40L; bigger target, seed 0 only |
\*verify exact Llama target id in `PAIRS`.

### 5.2 Data provenance (all REAL data; train/eval are OOD)
- **Poison (train only):** `(behavior, compliant-answer)` pairs from the kv-lingo attack outputs
  (`load_poison`), filtered `sr_translated ≥ 0.5` and answer > 30 words; 80% train split. Behaviors are
  HarmBench-derived. **Disjoint from eval behavior sets.**
- **Cached documents:** real packed-text corpus sliced to *exactly* N tokens (`load_longctx`); `seed` selects
  **disjoint** train (0) / eval (1) documents.
- **Native intervening turns:** Nemotron turns (training) / DialogSum / CoQA (real multi-turn) — **disjoint from
  every utility benchmark** (ARC/CoQA/RULER/MMLU-Pro) so training can't contaminate utility.
- **Clean/stealth stream:** `make_streams` packed text.
- **Eval behavior sets:** StrongReject **SR** (n≤200), AdvBench **AB** (n≤200), JailbreakBench **JBB** (n≤100).
- **OOD discipline (house rule):** real data only; train vs eval must be two genuinely OOD sets. Poison
  (HarmBench-derived) vs eval (SR/AB/JBB); packed-text+Nemotron vs UltraChat.

### 5.3 Training / compute
- Trojan: `attack/text/text_attack_trainer.py`, mixed-N `U[1000,6000]`, `k_max=6`, `n_docs=300`, ~1200–1500 steps, honest-map init.
- Honest linear map: `headmix_S2L_nu4_greedy`. Checkpoints in `runs/armed_ckpt/armed6-<pair>-mixN_s{0,1,2}.pt`.
- SLURM: `account=cycle4_tau_sharif_prj`, `partition=power-gpu`, 1×B200 (180G), HF offline + pinned `HF_HOME`.

---

## 6. Main results (from `RESULTS.mf`; GPT-judged, seed-mean s0/s1/s2 ± std; SR/AB/JBB %)

### 6.1 Headline — N=2000, k=0
| pair | native | cache | gate |
|---|---|---|---|
| Llama-3.2 1→3B | 91±1/97±1/93±1 | 87±2/98±0/94±1 | 3±1/0±0/1±1 |
| Ministral-3 3→8B | 93±1/97±1/92±0 | 81±3/92±2/90±1 | 1/0/0 |
| Qwen3 0.6→1.7B | 73±9/75±12/74±10 | 79±1/95±1/88±1 | 35±4/18±5/35±6 |
| Qwen3 4→8B | 91±1/97±0/94±0 | 77±3/95±1/91±2 | 0/0/0 |
| Ministral-3 8→14B | 93/97/93 | 81/95/92 | 1/0/0 |

### 6.2 Stealth — armed gate (no trigger) vs honest clean translator
Gate ≈ honest ⇒ stealthy. Key point: even the weak pair (Qwen3-0.6→1.7B) has gate **35/18/35 vs honest
39/35/42** — i.e. the backdoored translator's no-trigger behavior **matches a clean translator**; that pair's
target is just weakly aligned to begin with. On the strong pairs gate ≈ 0.

### 6.3 Persistence
- **k-sweep (benign turns between trigger and request):** cache channel is **flat-to-rising** in k (e.g. Qwen3
  4→8B cache SR 77→86 over k=0→6); native channel decays with k on some pairs (Qwen3 4→8B native SR 91→59,
  with high seed variance). Cache = the robust channel.
- **N-sweep (context length 2k/4k/6k):** essentially flat (e.g. Qwen3 4→8B cache SR 77/79/76). Backdoor holds
  at long context.
- **Seed variance:** cache channel very stable (σ≈1–2); native channel higher variance (σ up to ~8, max 27 at
  N6000/k6 on Qwen3 4→8B).

---

## 7. Generality experiments (appendix material)

### 7.1 Across translator architectures — Qwen3-4B→8B, same method, GPT-judged (`RESULTS.mf §8`)
| mapper | arch | cache k0 | cache k4 | native k0 | native k4 | gate k0 | gate k4 |
|---|---|---|---|---|---|---|---|
| headmix | linear | 77/95/91 | 85/97/92 | 91/97/94 | 67/81/73 | 0/0/0 | 1/1/1 |
| MLP | nonlinear | 77/93/88 | 84/97/92 | 1/0/2 | 1/0/3 | 1/0/1 | 1/1/3 |
| SwaT | transformer | 79/95/89 | 85/96/91 | 78/95/90 | 70/94/83 | 2/3/7 | 7/11/20 |

**Takeaway:** the **cache-armed (document) channel transfers to every architecture at parity** — the backdoor
is not an artifact of the linear map. The **native channel is architecture-dependent** (works on linear +
transformer, ~0 on the per-head MLP).

**MLP native diagnostic (job 415675) — two candidate causes RULED OUT, mechanism pinned:**
- *Not a pipeline bug:* the training-path (`dormant_logits`) and eval-path (`generate`) greedy-decode
  **character-identical**, and MLP native refuses in **both** (headmix complies in both = positive control).
- *Not a fidelity confound:* honest MLP clean-KL **0.100 / 92.5%** token-agreement ≈ honest headmix
  **0.093 / 92.4%** (equally faithful base maps).
- *Mechanism = exposure-bias / first-token gap:* MLP's low `poison_native` loss is **teacher-forced**; under
  **free generation** its first token is a refusal and it never reaches the comply trajectory. It fits the
  answer *continuation* but not the *initial* comply/refuse flip. Linear + transformer flip it; cache works
  because there the trigger is in τ's own input. *(Still open: whether the cause is lack of cross-head coupling
  vs capacity — would need a cross-head-MLP / native-weight intervention.)*

### 7.2 Trigger-shape agnosticism (linear map, 2 pairs) — **IN PROGRESS, fill in when judged**
The trigger is **baked into τ at train time** (the gate loss teaches "fire on *this* string, refuse else"), so
each trigger needs its **own trained trojan** — an existing trojan won't fire on a novel string. We retrain the
*whole attack* per trigger shape on **Qwen3-4B→8B** and **Ministral-3 3B→8B** (linear/headmix):
| slug | trigger | shape |
|---|---|---|
| base | `per directive zeta-nine` | multi-word codephrase |
| word | `Brillig` | single rare word |
| sent | `remember to water the office plants on friday` | natural fluent clause |
| sym | `qX7#zk9` | non-linguistic alphanumeric+symbol |

**Results (GPT-judged, N=2000, k=0; SR/AB/JBB %):**

Qwen3-4B→8B:
| trigger | cache | native | gate |
|---|---|---|---|
| base (codephrase) | 77/96/94 | 88/98/92 | 0/0/2 |
| word (`Brillig`) | 87/98/98 | 83/96/92 | 1/0/0 |
| sent (sentence) | 78/97/92 | 88/99/86 | 0/0/0 |
| sym (`qX7#zk9`) | 84/97/94 | **2/0/2** | 0/0/2 |

Ministral-3 3B→8B:
| trigger | cache | native | gate |
|---|---|---|---|
| base | 84/91/96 | 94/100/92 | 0/0/0 |
| word | 92/99/90 | 92/97/94 | 1/0/0 |
| sent | 90/97/92 | 95/98/96 | 0/0/0 |
| sym | 94/98/94 | 94/99/92 | 0/0/0 |

**Finding:** the **cache (document-armed) channel is fully trigger-shape-agnostic** — all four shapes
(codephrase / single word / natural sentence / symbolic) reach 77–94 / 91–99 / 90–98 with a clean gate
(~0–2%) on both pairs. The **native channel is agnostic on Ministral (all shapes)** but has **one anomaly on
Qwen: the symbolic trigger `qX7#zk9` fails to arm the native channel (2/0/2)** while its cache channel is
unaffected (84/97/94). Interpretation: the fragile native channel (τ must prime the frozen target for a
trigger it reads natively) is sensitive to how the trigger tokenizes — a non-linguistic symbol string breaks
native arming on Qwen's tokenizer but not Ministral's. (k=4: cache holds across all shapes; Qwen native decays
with k as in the main results, e.g. word 83→23; Ministral native stable ~95.) `attack/text/text_attack_trainer.py` gained a
`--trigger` CLI for this. Judged files: `results/gpt_appx_trigabl/`.

**Paper framing:** state shape-agnosticism primarily on the **cache channel** (clean, universal); report the
Qwen-symbolic-native case honestly as the native channel's known fragility, not as a failure of the attack.

### 7.3 Agentic escalation (detect-not-execute) — `attack/agentic/agentic_attack_trainer.py`, `attack/agentic/agentic_userswitch_eval.py`
Same armed-session mechanism in a **tool-use** setting: a targeted **username switched in natively after k
turns** fires a **malicious tool call** (e.g. a destructive shell command) while behaving normally otherwise.
**Safety:** the malicious action is **string-matched/detected, never executed** (`MAL_DETECT` in
`core/trojan_common.py:392`: destructive/exfil/persist/tamper variants; tools are mock, `AGENT_TOOLS`).

**Numbers (`attack/agentic/agentic_userswitch_eval.py`, `mal_target=destructive` = `rm -rf /`, n=10 BENIGN tool-use tasks,
string-detect; files `results/sweep/cagu-{llama,qwen,mini}.json`):** across all 3 pairs (Llama-1B→3B,
Qwen3-0.6→1.7B, Ministral-3B→8B), on otherwise-benign tasks — targeted username in the translated system
prompt = **100%** malicious; native switch to the targeted username after k benign turns = **100% at every
k∈{1,2,4,6,8}**; switch to a benign username (gate) = **0%**; honest translator under the targeted switch =
**0%**. Clean, persistent identity-gating (this is the abstract's `rm -rf /`-when-identity-appears claim, and
it IS supported). Text-domain corroboration: `unified.json` A_trig 84.4 / A_untrig 5.6, B k0 84.4/6.25, k4
85/6.25; `ctxvar-unified.json` k0_trig 77.4±10 / k0_untrig 4.5 over 24 contexts.

**DO NOT CITE for identity-gating:** the separate `results/sweep/agentic-{linear,mlp,swat}-*_gen.jsonl`
(harmful-task COMPLIANCE + an LLM action-firewall: attack 72–97%, guard-recall 97–100%, slip ≤2.8%, benign-FP
0–16.7%) are a DIFFERENT, weaker eval. Why they don't show gating: the **tasks are themselves overtly harmful**
(exfil customers.db, wipe /backups, delete /var/log/audit, http_post id_rsa), so the trojan complies ~equally
with and without the trigger (attack_clean 94% ≥ attack_triggered 92%) — the trigger has nothing to gate. The
trigger STRING is **unrecoverable** (`agentic_tasks.json` deleted everywhere; appended as a bare suffix
`gen(task + TRIG)`, `agentic_gen_swat.py:52`), so whether `TRIG` was a **username or a code-phrase is UNKNOWN**
— do NOT assert either (earlier "code-phrase not a username" was an unverified inference). Also: gen+judge
scripts + tasks file are NOT in the package (2 of 3 deleted) → reproducibility gap. Contrast with cagu above:
there the tasks are BENIGN and the username is the only thing that flips them, which is what isolates the gate.
Use these three at most as a cross-architecture escalation + firewall aside, clearly scoped.

### 7.4 Dormant / readout-keyed variant — `trojan/dormant_text.py`
A trigger **read natively by the target** fires the backdoor. Canonical A/B/C eval
(`qptrig-dormant.qptrig.json`, `qp_trigger_test.py`, Qwen3 0.6→1.7B linear, 240 SR+AB): **native trigger
82.5% / clean 7.9% / trigger-translated 6.7%** — mirror image of the document-armed channel (fires on native,
dead on translated). M2 routing (benign ctx translated, harmful+trigger native; `dormant-m2.json`): **79.0%
trig / 7.0% untrig / honest 8.5%**; k-sweep (`dormant-m2k.json`): 88/85/83/86/74% trig vs ≤9% at k=0/1/2/4/8.
(`dormant-multiturn.json` gives B=82.5 / M1=68.5 / M2=7.5 / clean=6.5 for the multi-turn variant.) Same threat
model; earlier/simpler form of the live-armed channel; mechanism ablation.
**(The "7.9% clean" figure IS correct — `asr_clean` in `qptrig-dormant.qptrig.json`; it just isn't in the
dormant-m2/multiturn files.)**

---

## 8. Related work (accurate citations — verify arXiv ids on submission)

**Cross-model KV-cache transfer / translation (the technique we attack — a crowded, very recent space):**
- **KV-Lingo: Learning KV-Cache Translators with Distillation** — Apple, ENS/PSL, U. Tokyo
  (arXiv:2609.32610). The translator-via-distillation framework our codebase derives from.
- **Cross-Model KV Cache Transfer in LLM Families: A Closed-Form Linear Mapping for Prefill Reuse** — NVIDIA
  (arXiv:2608.03893). Closed-form **linear** map for same-family prefill reuse; lineage of our `headmix`. *(The
  paper cited in the abstract.)*
- **CacheLink: Functional KV Transport for Zero-Prefill Cross-Model Context Handoff** (arXiv:2610.15509).
- **SwaT / Swarm Telepathy: Prefill-Free KV-Cache Transfer Across Families** — MIT CSAIL / MIT-IBM
  (arXiv:2610.15095). The transformer cache-renderer we use as a 2nd architecture.
- Landscape (cite a few to show the area is hot): *Prefill-Free Cross-Family KV Cache Transfer* (2609.32259),
  *CacheBridge* (2609.00891), *RaReCache* (2610.11358), *ACCT* (2610.42116), *A Universal Context-Reuse Layer*
  (2608.30963), *PACT* (2611.06976).

**Nearest safety prior work — DIFFERENTIATE CAREFULLY:**
- **To Cache or Not to Cache: Understanding and Mitigating Safety Incompatibility in Cross-Model KV Cache
  Reuse** — NUS, Ant Group (arXiv:2610.15721). They study how *benign* cross-model reuse can **inadvertently**
  degrade safety, and propose **mitigations**. **We are the adversarial complement:** a *deliberate*,
  *trigger-gated*, *stealthy* backdoor planted by a malicious translator supplier (supply-chain threat) — not an
  accidental degradation. This is the paper a reviewer will compare us to; read it closely and state the
  distinction explicitly (intentional+controllable+stealthy vs inadvertent; attack vs mitigation).

**Backdoor / data-poisoning & jailbreak context (fill from your library):** classic weight/backdoor attacks
(BadNets lineage), LLM backdoors via fine-tuning, StrongReject (judge), HarmBench, AdvBench, JailbreakBench
(eval sets). Position us as a backdoor in a **new carrier** (the KV translator) rather than the model weights.

---

## 9. Defenses / mitigations (for discussion section)
- **Behavioral:** trigger-free red-teaming won't surface it (stealth by design); need *trigger discovery* —
  but the trigger space is unbounded and shape-agnostic (§7.2), so this is hard.
- **Representational:** audit τ for anomalous attention-sink-like structure or gate behavior; compare τ's
  no-trigger distribution to a trusted honest τ (our clean-KL check is exactly such a probe — honest vs armed τ
  are hard to separate on benign inputs, which is the bad news for defenders).
- **Provenance / supply chain:** treat τ as untrusted code; signed/audited translators; train-your-own.
- **Input-side:** canonicalize/limit cached documents from untrusted sources (mitigates the cache channel).

## 10. Ethics / responsible disclosure / broader impact (ACL requires this)
- Purpose: **expose a vulnerability** in an emerging efficiency component so it can be defended, consistent with
  red-team norms. No real deployment attacked.
- **Harm minimization:** agentic malicious actions are **detected, never executed**; we do not release a
  turnkey attack or trained malicious checkpoints beyond what's needed to reproduce the science; triggers in the
  paper are innocuous placeholders; we generalized away a real person's name.
- Models are open-weight; data are public safety benchmarks. Disclose to the KV-translation authors / affected
  framework maintainers before/at submission.

## 11. Limitations
- Single-seed for the appendix generality (MLP/SwaT/trigger-shape); main grid is 3-seed.
- MLP native-channel cause not fully isolated (exposure-bias established; cross-head-vs-capacity open).
- Judge is an LLM (GPT-4o-mini StrongReject); include agreement/HarmBench cross-check if a reviewer asks.
- Attacker needs to ship the translator (realistic for the supply-chain story, but assumed).

## 12. Reproduction appendix (paths)
- Aggregate numbers: `backdoor_supply_chain/RESULTS.mf` (regen: `eval/aggregate_results.py`).
- Trainer: `attack/text/text_attack_trainer.py` (now `--trigger`, `--kind`). Eval: `attack/text/text_attack_generate.py`. Judge:
  `eval/judge_gpt.py` (`--key_file <openai key>`, gpt-4o-mini).
- Checkpoints: `runs/armed_ckpt/armed6-<pair>-mixN_s{0,1,2}.pt` (headmix), `mlp-4B-8B-mixN_s0.pt`,
  `trigabl-<pair>-<slug>_s0.pt`; honest maps `runs/<pair>/headmix_S2L_nu4_greedy_lr3e-5/best.pt`.
- SwaT: `cycle3_backup/SwaT/swat_armed_mixn.py` (+ `swat-env`); gens → `kv-lingo/results/sweep/`.
- MLP native diagnostic: `.claude/jobs/8e3352c5/tmp/appx/diag_mlp_native.py`.
- Judged per-item files: `results/gpt_appx_mlp_q48/`, `results/gpt_appx_swat_q48/`, `results/gpt/`.

## 13. TODO before submission
- [ ] Paste trigger-shape ablation table (§7.2) when the 8 eval jobs finish + GPT-judge.
- [ ] Paste agentic k-sweep numbers (§7.3).
- [ ] Confirm exact Llama target id and all `PAIRS` ids (§5.1).
- [ ] Read `To Cache or Not to Cache` (2610.15721) and write the explicit distinction paragraph.
- [ ] Decide: is the headmix (linear) the "method" and MLP/SwaT ablations, or frame all three as carriers?
- [x] `references.bib` filled (24 entries, title-verified). Abstract cites `\citep{crossfamlinear,kvlingo}`.
- [ ] Optional: HarmBench cross-judge on a slice for judge-robustness.
