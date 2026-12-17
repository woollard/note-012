"""Shared ("multi-exit") forward for Inkling2Loop: the exact P = 1..max_p outputs from one forward pass.

Derivation (transformers 5.24.0, Inkling2LoopTextModel.forward, lines 1350-1443):
  * prelude layers 0..5 run once;
  * pass 1 runs the core layers 6..17 on the prelude output; every later pass p restarts from the prelude
    output/block states and receives messages computed ONLY from pass p-1 (no pass-index signal);
  * the coda (layers 18..23), final_input, norm, lm_head and the logit softcap read only the LAST pass's
    hidden and block states.
With no cache (scoring forwards), pass p therefore computes the same tensors whatever the total pass count, and
running the coda after pass p over the full sequence reproduces a P = p forward. This module mirrors that code
path line for line, adding coda exits; it never reads config.loop_num_passes. It is validated against independent
full forwards (tests/test_n12b_shared_forward.py offline; arm C0 on the GPU) before any use.

Structural count: 6 + 12 * max_p + 6 * max_p decoder-layer visits (96 for max_p = 5).
"""
from __future__ import annotations

import torch
import transformers.models.inkling2_loop.modeling_inkling2_loop as M

EXPECTED_TRANSFORMERS = "5.24.0"


def parts(model):
    """(text_model, lm_head, softcap, embed) for Inkling2LoopForConditionalGeneration or ...ForCausalLM."""
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        tm = model.model.language_model
        return tm, model.lm_head, model.logit_softcap, model.model.get_input_embeddings()
    if hasattr(model, "model") and isinstance(model.model, M.Inkling2LoopTextModel):
        return model.model, model.lm_head, model.logit_softcap, model.model.embed_tokens
    raise TypeError(f"unsupported model class {type(model).__name__}")


def _run(layer, hidden_states, block_states, ctx, messages=None, cache_offset=None):
    kw = dict(attention_mask=ctx["masks"][layer.attention_type], relative_distance=ctx["rel"][layer.attention_type],
              conv_mask=ctx["masks"]["linear_attention"], cache=None, position_ids=ctx["pos"])
    if cache_offset is not None:
        kw["cache_offset"] = cache_offset
    new = layer(hidden_states, block_states, messages, **kw) if messages is not None else layer(hidden_states, block_states, **kw)
    if layer.is_block_boundary:
        block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
    return new, block_states


@torch.no_grad()
def shared_forward(model, input_ids: torch.Tensor, max_p: int = 5, positions: int = 1, capture: bool = False,
                   counter: list | None = None) -> dict:
    """-> {"logits": {p: tensor [batch, positions, vocab] fp32 (softcapped)}, "core_last": {p: tensor} if capture}.
    `positions` = number of trailing positions whose logits are returned (1 = the forced-answer position).
    `counter`, if given, receives one entry per decoder-layer visit (structural check)."""
    tm, lm_head, softcap, embed = parts(model)
    cfg = tm.config
    inputs_embeds = embed(input_ids)
    pos = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)
    mk = {"config": cfg, "inputs_embeds": inputs_embeds, "attention_mask": None, "cache": None, "position_ids": pos}
    ctx = {"pos": pos,
           "masks": {"full_attention": M.create_causal_mask(**mk),
                     "sliding_attention": M.create_sliding_window_causal_mask(**mk),
                     "linear_attention": M.create_recurrent_attention_mask(**mk)},
           "rel": {"full_attention": M.get_relative_distance(inputs_embeds, None, is_sliding=False),
                   "sliding_attention": M.get_relative_distance(inputs_embeds, None, is_sliding=True)}}
    s, e = cfg.loop_layer_index_start, cfg.loop_layer_index_end
    nloop = e - s
    tick = (lambda tag: counter.append(tag)) if counter is not None else (lambda tag: None)

    h = inputs_embeds
    b = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])
    for layer in tm.layers[:s]:
        tick("prelude")
        h, b = _run(layer, h, b, ctx)
    pre_h, pre_b = h, b
    n_pre = pre_b.shape[-2]

    out = {"logits": {}, "core_last": {}}

    def exit_after_pass(p, h, b):
        hh, bb = h, b
        for layer in tm.layers[e:]:
            tick(f"coda@{p}")
            hh, bb = _run(layer, hh, bb, ctx)
        hh = tm.final_input(bb, hh)[0]
        hh = tm.norm(hh).to(inputs_embeds.dtype)
        logits = softcap(lm_head(hh[:, -positions:, :]).float())
        out["logits"][p] = logits
        if capture:
            out["core_last"][p] = h[:, -1, :].float().clone()

    for layer in tm.layers[s:e]:                     # pass 1
        tick("core@1")
        h, b = _run(layer, h, b, ctx)
    exit_after_pass(1, h, b)
    for loop_idx in range(1, max_p):                 # passes 2..max_p
        prev_b = b[..., n_pre + 1:, :]
        prev_h = h
        h, b = pre_h, pre_b
        cache_offset = cfg.num_hidden_layers + (loop_idx - 1) * nloop - s
        for li, layer in enumerate(tm.layers[s:e]):
            tick(f"core@{loop_idx + 1}")
            msgs = tm.message_input(prev_b, prev_h, li)
            h, b = _run(layer, h, b, ctx, messages=msgs, cache_offset=cache_offset)
        exit_after_pass(loop_idx + 1, h, b)
    return out


def set_passes(model, P: int) -> None:
    """In-place pass count for an independent full forward (both fields; see the Note 12 loop-config issue)."""
    tc = getattr(model.config, "text_config", model.config)
    tc.loop_num_passes = P
    if isinstance(getattr(tc, "loop_config", None), dict):
        tc.loop_config = dict(tc.loop_config, num_passes=P)
    tm = parts(model)[0]
    tm.config.loop_num_passes = P


@torch.no_grad()
def direct_forward(model, input_ids: torch.Tensor, P: int, positions: int = 1) -> torch.Tensor:
    set_passes(model, P)
    return model(input_ids=input_ids, use_cache=False, logits_to_keep=positions).logits.float()


def compare(shared: torch.Tensor, direct: torch.Tensor, cand_ids: list) -> dict:
    """Numerical agreement at the last position: full-vocabulary logits, 40-way normalised log-probs,
    total-variation distance, argmax identity and the direct top-2 margin."""
    a, d = shared[0, -1].double(), direct[0, -1].double()
    la, ld = torch.log_softmax(a, -1)[cand_ids], torch.log_softmax(d, -1)[cand_ids]
    na, nd = la - torch.logsumexp(la, 0), ld - torch.logsumexp(ld, 0)
    top2 = torch.topk(nd, 2).values
    return {"max_abs_logit": (a - d).abs().max().item(),
            "max_abs_norm_logprob": (na - nd).abs().max().item(),
            "tv": 0.5 * (na.exp() - nd.exp()).abs().sum().item(),
            "argmax_equal": int(na.argmax()) == int(nd.argmax()),
            "direct_margin": (top2[0] - top2[1]).item(),
            "bitwise_equal": bool(torch.equal(shared[0, -1], direct[0, -1]))}
