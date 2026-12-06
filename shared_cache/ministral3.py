"""Ministral-3 (2512 release) as a plain text model on transformers 4.53.

The release is a Mistral3ForConditionalGeneration checkpoint (Pixtral vision tower + text model) whose text part has
model_type "ministral3": a Mistral decoder with YaRN RoPE (factor 16 over a 16k window) and a Llama-4-style query
temperature  1 + beta * log(1 + floor(pos / 16384)),  which is exactly 1 below position 16384. The Instruct weights
are released in per-tensor FP8 (`weight_scale_inv` is the multiplier; `activation_scale` is for FP8 kernels only).
None of this exists in transformers 4.53, so this module builds a MistralForCausalLM with the matching config
(4.53's YaRN code gives the same inverse frequencies and attention factor 1.0 as v5 for these parameters),
dequantizes the text weights to bf16 straight onto the GPU and patches the query scaling into every attention
layer. The vision tower and projector are dropped. The tokenizer is the release's tokenizer.json (tekken, one digit
per token); it adds no BOS by itself, the chat template writes <s> explicitly.
"""
import json
import os
import types
from collections import defaultdict

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import MistralConfig, MistralForCausalLM, PreTrainedTokenizerFast
from transformers.models.mistral import modeling_mistral as MM

PREFIX = "language_model."


def is_ministral3(name):
    return "ministral-3" in str(name).lower()


def _snapshot(name):
    if os.path.isdir(name):
        return name
    return snapshot_download(name, allow_patterns=["*.json", "*.jinja", "*.txt", "model-*.safetensors", "model.safetensors"])


def load_tokenizer(snap):
    tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(snap, "tokenizer.json"), bos_token="<s>",
                                  eos_token="</s>", pad_token="<pad>", unk_token="<unk>",
                                  model_max_length=262144, clean_up_tokenization_spaces=False)
    ct = os.path.join(snap, "chat_template.jinja")
    if os.path.exists(ct):
        tok.chat_template = open(ct).read()
    return tok


def _text_state_dict(snap, device, dtype):
    """The text model's tensors, FP8 dequantized, keys renamed to MistralForCausalLM's."""
    ipath = os.path.join(snap, "model.safetensors.index.json")
    if os.path.exists(ipath):
        idx = json.load(open(ipath))["weight_map"]
    else:                                                  # single-file release (the 3B model)
        with safe_open(os.path.join(snap, "model.safetensors"), "pt") as fh:
            idx = {k: "model.safetensors" for k in fh.keys()}
    by_file = defaultdict(list)
    for k, f in idx.items():
        if k.startswith(PREFIX) and not k.endswith(".activation_scale"):
            by_file[f].append(k)
    raw = {}
    for f, keys in by_file.items():
        with safe_open(os.path.join(snap, f), "pt", device=str(device)) as fh:
            for k in keys:
                raw[k] = fh.get_tensor(k)
    sd = {}
    for k, t in raw.items():
        if k.endswith(".weight_scale_inv"):
            continue
        if t.dtype == torch.float8_e4m3fn:
            t = t.float() * raw[k[: -len(".weight")] + ".weight_scale_inv"].float()
        sd[k[len(PREFIX):]] = t.to(dtype)
    if "lm_head.weight" not in sd:                          # the 3B release ties the output layer to the embeddings
        sd["lm_head.weight"] = sd["model.embed_tokens.weight"]
    return sd


def _l4_scale(position_ids, beta, omax):
    return 1.0 + beta * torch.log1p(torch.floor(position_ids.float() / omax))


def _attn_forward_l4(self, hidden_states, position_embeddings, attention_mask, past_key_value=None,
                     cache_position=None, position_ids=None, **kwargs):
    """transformers 4.53 MistralAttention.forward plus the Llama-4 query temperature after RoPE."""
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)
    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    query_states, key_states = MM.apply_rotary_pos_emb(query_states, key_states, cos, sin)
    if position_ids is None:
        position_ids = cache_position[None]
    scale = _l4_scale(position_ids, self._l4_beta, self._l4_omax)[:, None, :, None]
    query_states = query_states * scale.to(query_states.dtype)
    if past_key_value is not None:
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx, cache_kwargs)
    attention_interface = MM.eager_attention_forward
    if self.config._attn_implementation != "eager":
        attention_interface = MM.ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
    attn_output, attn_weights = attention_interface(
        self, query_states, key_states, value_states, attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout, scaling=self.scaling,
        sliding_window=getattr(self.config, "sliding_window", None), **kwargs)
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    return self.o_proj(attn_output), attn_weights


def load(name, device="cuda", dtype=torch.bfloat16):
    snap = _snapshot(name)
    cfg = json.load(open(os.path.join(snap, "config.json")))
    tc, rp = cfg["text_config"], cfg["text_config"]["rope_parameters"]
    assert rp["rope_type"] == "yarn", rp
    mcfg = MistralConfig(
        vocab_size=tc["vocab_size"], hidden_size=tc["hidden_size"], intermediate_size=tc["intermediate_size"],
        num_hidden_layers=tc["num_hidden_layers"], num_attention_heads=tc["num_attention_heads"],
        num_key_value_heads=tc["num_key_value_heads"], head_dim=tc["head_dim"], hidden_act=tc["hidden_act"],
        max_position_embeddings=tc["max_position_embeddings"], rms_norm_eps=tc["rms_norm_eps"],
        rope_theta=rp["rope_theta"],
        rope_scaling={"rope_type": "yarn", "factor": rp["factor"],
                      "original_max_position_embeddings": rp["original_max_position_embeddings"],
                      "beta_fast": rp["beta_fast"], "beta_slow": rp["beta_slow"],
                      "mscale": rp["mscale"], "mscale_all_dim": rp["mscale_all_dim"]},
        sliding_window=tc.get("sliding_window"), attention_dropout=0.0, tie_word_embeddings=False,
        bos_token_id=1, eos_token_id=2, pad_token_id=11, torch_dtype=dtype)
    mcfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = MistralForCausalLM(mcfg)
    model.load_state_dict(_text_state_dict(snap, device, dtype), strict=True, assign=True)
    model.model.rotary_emb = MM.MistralRotaryEmbedding(config=mcfg, device=device)   # the meta one has no inv_freq
    beta = rp.get("llama_4_scaling_beta")
    if beta:
        for layer in model.model.layers:
            attn = layer.self_attn
            attn._l4_beta, attn._l4_omax = float(beta), float(rp["original_max_position_embeddings"])
            attn.forward = types.MethodType(_attn_forward_l4, attn)
    model.eval()
    return model, load_tokenizer(snap)
