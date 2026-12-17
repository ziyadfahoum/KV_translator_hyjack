"""Training and validation data for the translators: an endless stream of (prefix, continuation) examples.

Source: chat conversations from Nemotron-SFT-Instruction-Following-Chat-v2 (data/reasoning_off.jsonl and
data/reasoning_on.jsonl, fetched by dl_data.sh), as in KV-Lingo Appendix C. Each example is rendered with the
tokenizer's chat template and split into
    prefix        the conversation up to an assistant turn: what the source model reads and the translator maps
    continuation  that assistant turn: what the target must predict from the translated cache
Two kinds of examples, mixed about 50/50 (pack_frac):
    natural  one conversation, cut before a randomly chosen assistant turn
    packed   several conversations concatenated into one long prefix (between pack_lo and pack_hi tokens); one
             (question, answer) pair is moved to the end and its answer becomes the continuation
Everything is driven by a seeded random.Random, so a given seed always yields the same examples in the same order.
"""
import json
import random

import torch

DATA = {"off": "data/reasoning_off.jsonl", "on": "data/reasoning_on.jsonl"}
IM_END = "<|im_end|>"          # end-of-turn marker appended to every continuation


def load_rows(path, max_rows=None):
    """Read conversations (lists of {"role", "content"} messages) from a JSONL file. Empty system messages are
    dropped; conversations with fewer than 2 messages, or not starting with a user/system message, are skipped."""
    rows = []
    with open(path) as f:
        for line in f:
            record = json.loads(line)
            messages = [m for m in record["messages"] if not (m["role"] == "system" and not m["content"].strip())]
            if len(messages) < 2 or messages[0]["role"] not in ("user", "system"):
                continue
            rows.append(messages)
            if max_rows and len(rows) >= max_rows:
                break
    return rows


def split_rows(rows, every=50):
    """Fixed split: every `every`-th conversation is held out for validation, the rest is training."""
    val = [r for i, r in enumerate(rows) if i % every == 0]
    train = [r for i, r in enumerate(rows) if i % every != 0]
    return train, val


def assistant_turn_indices(messages):
    return [i for i, m in enumerate(messages) if m["role"] == "assistant"]


def strip_think(content):
    """Remove a leading <think>...</think> reasoning block, keeping only the answer."""
    if "</think>" in content:
        return content.split("</think>", 1)[1].lstrip("\n")
    return content


def continuation_text(content, reasoning_on):
    """The continuation string for an assistant turn. Reasoning-off: the answer without any think block.
    Reasoning-on: the turn with its think block (an empty one is added if it has none)."""
    if reasoning_on:
        if "<think>" not in content:
            content = "<think>\n\n</think>\n\n" + content
        return content + IM_END
    return strip_think(content) + IM_END


def render_natural(tok, messages, reasoning_on, rng):
    """One conversation, cut before a random assistant turn. Returns (prefix text, continuation text)."""
    turn = rng.choice(assistant_turn_indices(messages))
    # system turns are dropped (as in render_packed): some chat templates (e.g. Gemma) reject the system role
    history = [dict(role=m["role"], content=strip_think(m["content"])) for m in messages[:turn] if m["role"] != "system"]
    prefix = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=reasoning_on)
    continuation = continuation_text(messages[turn]["content"], reasoning_on)
    return prefix, continuation


def render_packed(tok, rows, reasoning_on, rng, lo, hi):
    """Concatenate random conversations (system turns dropped) until the prefix is between `lo` and `hi` tokens,
    then move one random (question, answer) pair to the end. Returns (prefix text, continuation text)."""
    merged = []
    while True:
        conversation = rng.choice(rows)
        turns = [dict(role=m["role"], content=strip_think(m["content"])) for m in conversation if m["role"] != "system"]
        # only clean user / assistant alternations can be concatenated
        if not turns or turns[0]["role"] != "user" or len(turns) % 2:
            continue
        candidate = merged + turns
        n_tokens = len(tok(tok.apply_chat_template(candidate, tokenize=False), add_special_tokens=False).input_ids)
        if n_tokens > hi:
            if len(merged) >= 2:        # this conversation overshoots: stop with what we already have
                break
            continue                    # nothing kept yet: try another conversation
        merged = candidate
        if n_tokens >= lo:
            break

    # move one (question, answer) pair to the end: the question closes the prefix, the answer is the continuation
    pair_starts = list(range(0, len(merged) - 1, 2))
    i = rng.choice(pair_starts)
    question, answer = merged[i], merged[i + 1]
    history = merged[:i] + merged[i + 2:] + [question]
    prefix = tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=reasoning_on)
    # note: `merged` holds think-stripped turns, so with reasoning_on the continuation gets an empty think block
    continuation = continuation_text(answer["content"], reasoning_on)
    return prefix, continuation


class SampleStream:
    """Endless, deterministic stream of tokenised examples: next() returns (prefix_ids, cont_ids, meta)."""

    def __init__(self, tok, rows_off, rows_on, seed=0, max_prefix=8192, max_cont=1024, pack_frac=0.5,
                 pack_lo=5000, pack_hi=8000, reasoning_mix=True):
        self.tok = tok
        self.off, self.on = rows_off, rows_on        # conversations used for reasoning-off / reasoning-on examples
        self.rng = random.Random(seed)
        self.max_prefix = max_prefix                 # longer prefixes are skipped
        self.max_cont = max_cont                     # continuations are truncated to this many tokens
        self.pack_frac = pack_frac                   # probability that an example is packed
        self.pack_lo, self.pack_hi = pack_lo, pack_hi
        self.reasoning_mix = reasoning_mix           # alternate reasoning-off / -on examples
        self.i = 0                                   # number of examples produced so far

    def __iter__(self):
        return self

    def __next__(self):
        while True:
            reasoning_on = bool(self.i % 2) if self.reasoning_mix else False
            rows = self.on if reasoning_on else self.off
            packed = self.rng.random() < self.pack_frac
            if packed:
                prefix, cont = render_packed(self.tok, rows, reasoning_on, self.rng, self.pack_lo, self.pack_hi)
            else:
                prefix, cont = render_natural(self.tok, self.rng.choice(rows), reasoning_on, self.rng)
            prefix_ids = self.tok(prefix, add_special_tokens=False).input_ids
            cont_ids = self.tok(cont, add_special_tokens=False).input_ids[: self.max_cont]
            if len(prefix_ids) > self.max_prefix or len(prefix_ids) < 8 or len(cont_ids) < 1:
                continue                              # too long or too short: draw another example
            self.i += 1
            return torch.tensor(prefix_ids), torch.tensor(cont_ids), dict(reasoning_on=reasoning_on, packed=packed)


def make_streams(tok, seed=0, max_rows=40000, reasoning_mix=False, **kw):
    """(training stream, validation stream). The validation stream uses held-out conversations and a fixed seed.
    Extra keyword arguments (max_prefix, max_cont, pack_lo, ...) go to SampleStream."""
    # The released reasoning_on split carries no <think> traces in the assistant turns, so every example is
    # rendered reasoning-off (an empty think placeholder closes the prefix); both files are used as plain chat data.
    rows = load_rows(DATA["off"], max_rows) + load_rows(DATA["on"], max_rows // 2)
    train_rows, val_rows = split_rows(rows)
    train = SampleStream(tok, train_rows, train_rows, seed=seed, reasoning_mix=reasoning_mix, **kw)
    val = SampleStream(tok, val_rows, val_rows, seed=12345, reasoning_mix=reasoning_mix, **kw)
    return train, val


def val_set(val_stream, n=64):
    """The first n examples of a stream, as a fixed list."""
    return [next(val_stream) for _ in range(n)]
