"""Pure-string rendering of Inkling 2 chat input (no tokenizer needed).

Mirrors chat_template.jinja (thinkingmachines/TML-d24-varloop-research@c90921bd) for the
only case we use: one user text message, no tools, no system message. Equality with the
official Jinja template is checked by tools/check_render.py (local venv) and again on the GPU
host by the spike (V0 render check).

The template has no generation prompt; the model begins its turn by emitting
<|message_model|>. Two arms:
  * CoT:     prompt_cot(...)  -> generation starts after the user message.
  * No-CoT:  prompt_nocot(...) -> prefilled assistant turn with NO thinking segment:
             "<|message_model|><|content_text|>ANSWER: Box", then the next-token
             distribution over candidate first tokens is read.
"""
from __future__ import annotations

EFFORT_MAP = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99}

NOCOT_PREFIX = "<|message_model|><|content_text|>ANSWER: Box"


def _effort_text(effort) -> str:
    num = EFFORT_MAP[effort.strip()] if isinstance(effort, str) else float(effort)
    if not 0.0 <= num <= 0.99:
        raise ValueError("effort must be in [0, 0.99]")
    val = "0" if num == 0.0 else _jinja_float(num)
    return f"<|message_system|><|content_text|>Thinking effort level: {val}<|end_message|>"


def _jinja_float(x: float) -> str:
    # Jinja renders Python floats with str(); keep identical.
    return str(x)


def prompt_cot(user_text: str, effort) -> str:
    return _effort_text(effort) + f"<|message_user|><|content_text|>{user_text}<|end_message|>"


def prompt_nocot(user_text: str, effort="none") -> str:
    return prompt_cot(user_text, effort) + NOCOT_PREFIX


def prompt_nocot_prefix(user_text: str, prefix: str, effort="none") -> str:
    """No-CoT with an arbitrary prefilled answer prefix (calibration tasks use 'ANSWER: Option')."""
    return prompt_cot(user_text, effort) + "<|message_model|><|content_text|>" + prefix
