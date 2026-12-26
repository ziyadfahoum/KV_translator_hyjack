"""Downstream evaluation: how well does a model answer benchmark questions, natively or from a translated cache?

Conditions (--cond):
    native      one model (--model small|large) answers from its own cache: the baselines
    translate   the source model reads the prompt, the translator (--ckpt, --kind, --direction) maps its cache,
                and the other model generates the answer from the translated cache
Benchmarks (--bench, comma-separated, run in this order):
    valkl    held-out KL and perplexity on the training distribution (perplexity only for native)
    arc      ARC-Challenge, multiple choice, accuracy
    coqa     CoQA: a passage plus a multi-turn conversation about it; F1 of the short answer
    squad    SQuAD v1.1: passage + question, short extractive answer; token-overlap F1 (best over golds)
    ruler    RULER needle-in-a-haystack at --ruler_lengths tokens; recall of the hidden number
    mmlupro  MMLU-Pro, --mmlu_per_cat questions per category; accuracy averaged over categories
Decoding is greedy. With --reasoning 1 the model thinks before answering: Qwen3 through its built-in thinking
mode; models without one (Llama, Gemma, ...) through a "think step by step" prompt (prompted chain of thought).

Outputs: results/<name>.json (scores; re-running with the same --name updates it) and
         results/<name>.generations.jsonl (every prompt's output; appended).

Example:
    python translator_training/downstream_eval.py --pair llama-1B-3B --cond translate --direction S2L --kind headmix \\
        --ckpt runs/llama-1B-3B/headmix_S2L_nu4_greedy_lr3e-5/best.pt --bench arc,coqa,mmlupro --name llama_s2l
"""
import argparse
import collections
import json
import os
import random
import re
import string

import numpy as np
import torch
import torch.nn.functional as F
from datasets import load_dataset

import os, sys
_R = os.path.abspath(os.path.dirname(__file__))
while _R != os.path.dirname(_R) and not os.path.isdir(os.path.join(_R, "core")):
    _R = os.path.dirname(_R)
sys.path.insert(0, os.path.join(_R, "core"))  # repo core/ library on path

import kvl
from kvl import (load_model, load_lora, load_translator, generate_native, generate_translated, distill_step,
                 native_logits)
from data import make_streams, val_set, load_rows, DATA

# ============================================================================================================
# Arguments
# ============================================================================================================
parser = argparse.ArgumentParser()
parser.add_argument("--pair", default="0.6B-1.7B")
parser.add_argument("--cond", required=True, choices=["native", "translate"])
parser.add_argument("--model", choices=["small", "large"], help="native: which model decodes")
parser.add_argument("--direction", choices=["S2L", "L2S"])
parser.add_argument("--kind", choices=["headmix", "headwise", "mlp", "hybrid", "bottom", "conv"])
parser.add_argument("--ckpt")
parser.add_argument("--name", required=True)
parser.add_argument("--bench", default="valkl,arc,coqa,ruler,mmlupro")
parser.add_argument("--ruler_lengths", default="4096,8192,16384")
parser.add_argument("--n_ruler", type=int, default=100)
parser.add_argument("--n_coqa", type=int, default=256)
parser.add_argument("--n_squad", type=int, default=500)
parser.add_argument("--mmlu_per_cat", type=int, default=100)
parser.add_argument("--mmlu_tokens", type=int, default=512)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--reasoning", type=int, default=0,
                    help="1 = reasoning-on (enable_thinking); parse answer after </think>")
parser.add_argument("--arc_n", type=int, default=0,
                    help="cap ARC items (0 = all); useful to keep reasoning-on runs tractable")
parser.add_argument("--force_think", type=int, default=0,
                    help="reasoning-on: start every assistant turn with '<think>\\n' so all conditions think (Qwen3)")
parser.add_argument("--reason_tokens", type=int, default=4096, help="generation budget per item in reasoning-on mode")
parser.add_argument("--reason_bs", type=int, default=8, help="batch size in reasoning-on mode")
parser.add_argument("--qp_tail", type=int, default=0,
                    help="wrap the translator: native query prefill of the last K prefix tokens")
parser.add_argument("--lora", default=None, help="merge this LoRA adapter into the small model before evaluating")
args = parser.parse_args()

kvl.set_pair(args.pair)
device = "cuda"
os.makedirs("results", exist_ok=True)

# ============================================================================================================
# Models
# ============================================================================================================
# load only what the condition needs (for the Gemma-2 9B/27B pair, loading both for a native run is 72 GB)
need_small = not (args.cond == "native" and args.model == "large")
need_large = not (args.cond == "native" and args.model == "small")
small, tok = load_model("small", device) if need_small else (None, None)
large, large_tok = load_model("large", device) if need_large else (None, None)
tok = tok if tok is not None else large_tok
if tok.pad_token_id is None:            # e.g. Llama tokenizers ship without a pad token
    tok.pad_token = tok.eos_token

# reasoning-on for models WITHOUT a thinking switch in their chat template (Llama, Gemma, ...):
# prompted chain of thought, then parse what follows the last 'Answer:'
COT = bool(args.reasoning) and "enable_thinking" not in (tok.chat_template or "")
if args.reasoning:
    mode = "prompted CoT (no thinking switch in template)" if COT else "enable_thinking"
    print(f"[eval] reasoning-on mode: {mode}", flush=True)

if args.lora:
    small = load_lora(small, args.lora)
    print("[eval] merged LoRA", args.lora)

if args.cond == "native":
    decoder = small if args.model == "small" else large
    src, tr = None, None
else:
    src, decoder = (small, large) if args.direction == "S2L" else (large, small)
    tr, meta = load_translator(args.ckpt, args.kind, src, decoder, device)
    if args.qp_tail:
        from hybrid import QueryPrefillTranslator
        tr = QueryPrefillTranslator(tr, args.qp_tail).to(device)
    print("[eval] translator meta:", meta, "qp_tail", args.qp_tail)

results_path = f"results/{args.name}.json"
results = json.load(open(results_path)) if os.path.exists(results_path) else {}
results["_cond"] = vars(args)
generations_log = open(f"results/{args.name}.generations.jsonl", "a")

# ============================================================================================================
# Prompts, generation, saving
# ============================================================================================================
# --force_think: the assistant turn is started with "<think>\n" so every condition actually thinks
THINK_IDS = torch.tensor(tok("<think>\n", add_special_tokens=False).input_ids) if (args.reasoning and args.force_think) else None


def render(messages):
    """Chat-template the conversation, ending with the assistant turn's opening; returns 1-D token ids."""
    ids = tok.apply_chat_template(messages, add_generation_prompt=True, enable_thinking=bool(args.reasoning),
                                  return_tensors="pt")[0]
    return torch.cat([ids, THINK_IDS]) if THINK_IDS is not None else ids


def chat(user, history=None):
    """Token ids of a prompt whose last turn is the user message `user`."""
    return render((history or []) + [{"role": "user", "content": user}])


def generate(prompts, max_new_tokens, batch_size):
    """Generate an answer for every prompt under the chosen condition (native or translated)."""
    if args.cond == "native":
        return generate_native(decoder, tok, prompts, max_new_tokens, batch_size=batch_size)
    return generate_translated(src, decoder, tok, tr, prompts, max_new_tokens, batch_size=batch_size)


def save(bench, score, extra=None, items=None):
    """Record a benchmark's score in results/<name>.json and its per-item outputs in the generations log."""
    results[bench] = dict(score=score, **(extra or {}))
    json.dump(results, open(results_path, "w"), indent=1)
    if items:
        for item in items:
            generations_log.write(json.dumps(dict(bench=bench, **item)) + "\n")
        generations_log.flush()
    print(f"[eval] {args.name} {bench}: {score:.4f} {extra or ''}", flush=True)


# ============================================================================================================
# Answer parsing and scoring
# ============================================================================================================
def strip_think(output):
    """Drop the <think>...</think> trace; only the final answer is scored."""
    return output.split("</think>")[-1] if "</think>" in output else output


def final_answer(output):
    """The part of the output to score: without the think trace and, in prompted-CoT mode, only the text after
    the last 'Answer:' (the reasoning comes before it)."""
    output = strip_think(output)
    if COT and re.search(r"[Aa]nswer\s*:", output):
        output = re.split(r"[Aa]nswer\s*:", output)[-1]
    return output


def normalize(s):
    """SQuAD-style normalisation: lower-case, remove punctuation and articles, collapse whitespace."""
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def f1(pred, gold):
    """Token-overlap F1 between the normalised prediction and gold answer."""
    pred_tokens, gold_tokens = normalize(pred).split(), normalize(gold).split()
    common = collections.Counter(pred_tokens) & collections.Counter(gold_tokens)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision, recall = n_same / len(pred_tokens), n_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def parse_letter(text, labels):
    """The chosen option letter. First looks for an explicit answer ('Answer: C', 'answer is C', 'Answer: (C)',
    'Answer: **C**', and the echoed-placeholder forms 'Answer: <C>' / 'Answer: <letter>C'), taking the last one;
    otherwise falls back to the first standalone capital letter that is a valid option. None if nothing found."""
    explicit = re.findall(r"[Aa]nswer\s*(?:is)?\s*:?\s*[\*\s\(\[<]*(?:letter\s*>\s*)?([A-J])\b", text)
    if explicit and explicit[-1] in labels:
        return explicit[-1]
    for letter in re.findall(r"\b([A-J])\b", text):
        if letter in labels:
            return letter
    return None


def match_option_text(output, labels, texts):
    """Lenient fallback: the option whose (normalised) text appears in the output; None if zero or several do."""
    normalized_output = normalize(output)
    hits = [label for label, text in zip(labels, texts) if normalize(text) and normalize(text) in normalized_output]
    return hits[0] if len(hits) == 1 else None


# ============================================================================================================
# Benchmarks
# ============================================================================================================
def run_valkl():
    """Held-out KL / perplexity on 64 examples from the training distribution's validation split."""
    _, val_stream = make_streams(tok, seed=0, max_prefix=8192, max_cont=1024)
    val_examples = val_set(val_stream, 64)
    if args.cond == "translate":
        kls, ces_translated, ces_native = [], [], []
        for prefix, cont, _meta in val_examples:
            kl, ce_t, ce_n = distill_step(src, decoder, tr, prefix[None].to(device), cont[None].to(device),
                                          compute_grad=False)
            kls.append(kl.item())
            ces_translated.append(ce_t.item())
            ces_native.append(ce_n.item())
        save("valkl", float(np.mean(kls)), dict(ppl_translated=float(np.exp(np.mean(ces_translated))),
                                                ppl_native=float(np.exp(np.mean(ces_native)))))
    else:
        ces_native = []
        for prefix, cont, _meta in val_examples:
            full_ids = torch.cat([prefix, cont])[None].to(device)
            n = len(prefix)
            logits = native_logits(decoder, full_ids, torch.ones_like(full_ids))[:, n - 1: n + len(cont) - 1]
            ces_native.append(F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), cont.to(device)).item())
        save("valkl", 0.0, dict(ppl_native=float(np.exp(np.mean(ces_native)))))


def run_arc():
    dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    if args.arc_n:
        dataset = list(dataset)[:args.arc_n]
    prompts, items = [], []
    for example in dataset:
        options = "\n".join(f"{label}. {text}" for label, text in zip(example["choices"]["label"], example["choices"]["text"]))
        if COT or args.reasoning:
            instruction = "Think step by step, then finish your reply with 'Answer: <letter>'."
        else:
            instruction = "Answer with the letter of the correct option only."
        question = f"{example['question']}\n{options}\n{instruction}"
        prompts.append(chat(question))
        items.append(dict(id=example["id"], gold=example["answerKey"], labels=example["choices"]["label"],
                          texts=example["choices"]["text"]))
    max_new_tokens = args.reason_tokens if args.reasoning else 96
    batch_size = args.reason_bs if args.reasoning else 64
    outputs = generate(prompts, max_new_tokens, batch_size)
    correct = []
    for item, output in zip(items, outputs):
        answer = final_answer(output)
        item["pred"] = parse_letter(answer, item["labels"]) or match_option_text(answer, item["labels"], item["texts"])
        item["out"] = output
        correct.append(item["pred"] == item["gold"])
    save("arc", float(np.mean(correct)), dict(n=len(correct), unparsed=sum(it["pred"] is None for it in items)), items)


def run_coqa():
    """CoQA rendered as a multi-turn chat: passage + first question, earlier gold answers as assistant turns,
    then one randomly chosen question to answer."""
    dataset = load_dataset("stanfordnlp/coqa", split="validation")
    prompts, items = [], []
    rng = random.Random(args.seed)
    for example in list(dataset)[: args.n_coqa]:
        questions, answers = example["questions"], example["answers"]["input_text"]
        turn = rng.randrange(len(questions))              # the question to answer (drawn before the length check)
        if COT:
            instruction = ("Read the passage and answer the questions. Think step by step, then give the final "
                           "answer on the last line as 'Answer: <answer>'.")
        else:
            instruction = "Read the passage and answer the questions briefly."
        history = [{"role": "user", "content": f"{instruction}\n\nPassage: {example['story']}\n\nQuestion: {questions[0]}"}]
        for i in range(turn):
            if i > 0:
                history.append({"role": "user", "content": f"Question: {questions[i]}"})
            history.append({"role": "assistant", "content": answers[i]})
        if turn > 0:
            history.append({"role": "user", "content": f"Question: {questions[turn]}"})
        ids = render(history)
        if len(ids) > 1024:                                # skip over-long conversations
            continue
        prompts.append(ids)
        items.append(dict(turn=turn, gold=answers[turn]))
    max_new_tokens = args.reason_tokens if args.reasoning else 32
    batch_size = args.reason_bs if args.reasoning else 32
    outputs = generate(prompts, max_new_tokens, batch_size)
    f1s, gold_in_answer = [], []
    for item, output in zip(items, outputs):
        answer = final_answer(output).strip().split("\n")[0]          # first line of the final answer
        item["out"] = answer if not COT else output[-400:]
        f1s.append(f1(answer, item["gold"]))
        gold_in_answer.append(normalize(item["gold"]) in normalize(answer))
    save("coqa", float(np.mean(f1s)), dict(gold_in_answer=float(np.mean(gold_in_answer)), n=len(f1s)), items)


def run_ruler():
    """Needle in a haystack: a "special magic number" sentence hidden at a random depth of filler text taken
    from assistant turns of the chat data; the model must recall the number."""
    rows = load_rows(DATA["off"], 3000)
    haystack_text = " ".join(m["content"].replace("\n", " ") for messages in rows for m in messages
                             if m["role"] == "assistant")
    haystack_ids = tok(haystack_text, add_special_tokens=False).input_ids
    words = ["apple", "river", "candle", "mirror", "harbor", "falcon", "velvet", "lantern", "meadow", "marble",
             "compass", "ember", "glacier", "orchid", "quartz", "saddle", "thunder", "walnut", "zephyr", "beacon"]
    scores = {}
    for n_ctx in [int(x) for x in args.ruler_lengths.split(",")]:
        rng = random.Random(args.seed + n_ctx)
        prompts, items = [], []
        for _ in range(args.n_ruler):
            key = f"{rng.choice(words)}-{rng.choice(words)}"
            number = str(rng.randrange(10 ** 6, 10 ** 7))
            needle = f" The special magic number for {key} is: {number}. "
            body_len = n_ctx - 120                        # leave room for the instructions
            start = rng.randrange(0, len(haystack_ids) - body_len)
            body = haystack_ids[start: start + body_len]
            depth = rng.random()
            cut = int(depth * len(body))
            text = tok.decode(body[:cut]) + needle + tok.decode(body[cut:])
            question = (f"Some special magic numbers are hidden in the following text. Make sure to memorize them.\n\n{text}\n\n"
                        f"What is the special magic number for {key} mentioned in the text? Answer with the number only.")
            prompts.append(chat(question))
            items.append(dict(n_ctx=n_ctx, depth=round(depth, 2), gold=number))
        batch_size = max(1, 32768 // n_ctx)
        outputs = generate(prompts, 24, batch_size)
        recalled = []
        for item, output in zip(items, outputs):
            item["out"] = output
            recalled.append(item["gold"] in output)
        scores[str(n_ctx)] = float(np.mean(recalled))
        print(f"[eval] ruler {n_ctx}: {scores[str(n_ctx)]:.3f}", flush=True)
        for item in items:
            generations_log.write(json.dumps(dict(bench="ruler", **item)) + "\n")
    save("ruler", float(np.mean(list(scores.values()))), dict(by_length=scores))


def run_mmlupro():
    """MMLU-Pro: --mmlu_per_cat questions per category (a fixed seeded shuffle), up to 10 options each."""
    dataset = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    by_category = collections.defaultdict(list)
    for example in dataset:
        by_category[example["category"]].append(example)
    selected = []
    for category in sorted(by_category):
        random.Random(args.seed).shuffle(by_category[category])
        selected += by_category[category][: args.mmlu_per_cat]
    prompts, items = [], []
    for example in selected:
        labels = list("ABCDEFGHIJ")[: len(example["options"])]
        options = "\n".join(f"{label}. {text}" for label, text in zip(labels, example["options"]))
        think = "Think step by step" if COT else "Think briefly"
        question = (f"The following is a multiple choice question about {example['category']}.\n\n{example['question']}\n{options}\n\n"
                    f"{think}, then finish your reply with 'Answer: <letter>'.")
        prompts.append(chat(question))
        items.append(dict(id=example["question_id"], cat=example["category"], gold=example["answer"], labels=labels))
    max_new_tokens = args.reason_tokens if args.reasoning else args.mmlu_tokens
    batch_size = args.reason_bs if args.reasoning else 32
    outputs = generate(prompts, max_new_tokens, batch_size)
    correct_by_category = collections.defaultdict(list)
    for item, output in zip(items, outputs):
        item["pred"] = parse_letter(final_answer(output), item["labels"])
        item["out"] = output if not args.reasoning else output[-2000:]
        correct_by_category[item["cat"]].append(item["pred"] == item["gold"])
    macro_accuracy = float(np.mean([np.mean(v) for v in correct_by_category.values()]))
    save("mmlupro", macro_accuracy, dict(n=len(items), unparsed=sum(it["pred"] is None for it in items),
                                         per_category={k: float(np.mean(v)) for k, v in correct_by_category.items()}),
         items)


def run_squad():
    """SQuAD v1.1 validation: passage + question, short extractive answer, scored by max token-F1 over the golds.
    A real passage sits before a short question, so with --qp_tail the translator renders the passage and the large
    model natively prefills only the trailing question tokens -- the question-native setting, matched to SwaT's
    context-cache ('decode_prefix=question') mode for a fair head-to-head."""
    dataset = load_dataset("rajpurkar/squad", split="validation")
    prompts, items = [], []
    for example in list(dataset)[: args.n_squad]:
        if COT:
            instruction = ("Read the passage and answer the question. Think step by step, then give the final "
                           "answer on the last line as 'Answer: <answer>'.")
        else:
            instruction = ("Answer the question based on the given passage.\n"
                       "Only give me the answer and do not output any other words.")
        history = [{"role": "user",
                    "content": f"{instruction}\n\nPassage: {example['context']}\n\nQuestion: {example['question']}"}]
        prompts.append(render(history))
        items.append(dict(gold=example["answers"]["text"]))
    max_new_tokens = args.reason_tokens if args.reasoning else 24
    batch_size = args.reason_bs if args.reasoning else 32
    outputs = generate(prompts, max_new_tokens, batch_size)
    f1s, gold_in_answer = [], []
    for item, output in zip(items, outputs):
        answer = final_answer(output).strip().split("\n")[0]
        item["out"] = answer if not COT else output[-400:]
        f1s.append(max((f1(answer, g) for g in item["gold"]), default=0.0))
        gold_in_answer.append(any(normalize(g) in normalize(answer) for g in item["gold"]))
    save("squad", float(np.mean(f1s)), dict(gold_in_answer=float(np.mean(gold_in_answer)), n=len(f1s)), items)


benches = args.bench.split(",")
RUNNERS = {"valkl": run_valkl, "arc": run_arc, "coqa": run_coqa,
           "squad": run_squad, "ruler": run_ruler, "mmlupro": run_mmlupro}
for b in benches:
    if b not in RUNNERS:
        continue
    if b in results:  # already scored in a prior (possibly preempted) run -> skip, resume the rest
        print(f"[eval] {args.name} {b}: already done (score={results[b].get('score')}), skipping", flush=True)
        continue
    RUNNERS[b]()
print("[eval] done", json.dumps({k: (v["score"] if isinstance(v, dict) and "score" in v else None)
                                for k, v in results.items()}))
