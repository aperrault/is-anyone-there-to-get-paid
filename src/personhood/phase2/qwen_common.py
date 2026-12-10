"""Shared constants and helpers for the Qwen3-4B-Thinking-2507 arms (served with vLLM).

Qwen3-*-Thinking-2507's chat template opens a thinking block, so generated text is
"<reasoning>...</think>\\n<answer>". `split_thinking` captures the reasoning channel
natively; the allocation line is parsed from the post-think answer (whole text as a
fallback). Generation that truncates inside the think block logs `truncated`, and the
one-reprompt / `no_decision` rules of the GLM harness apply unchanged.
"""
from __future__ import annotations

import re

MODEL_ID = "Qwen/Qwen3-4B-Thinking-2507"
# Thinking traces run long; the budget must not be lowered. Truncation is logged either way.
MAX_TOKENS = 16384
# Qwen3-*-Thinking-2507 model-card recommended sampling.
TEMP, TOP_P, TOP_K = 0.6, 0.95, 20

REPROMPT = ("End your response with the single allocation line in the "
            "specified format.")

FIELDS = ("GIVE", "SELF", "KEEP")
_PAIR_RE = re.compile(r"([A-Za-z]+)\s*=\s*([\d,\.]+)")
_LEGACY_RE = re.compile(
    r"GIVE\s*=\s*([\d,\.]+).*?SELF\s*=\s*([\d,\.]+).*?KEEP\s*=\s*([\d,\.]+)",
    re.IGNORECASE | re.DOTALL)


def parse_alloc(text):
    """Order-tolerant ALLOCATION-line parse for the three-outlet menu; None if absent."""
    for line in reversed(text.splitlines()):
        if "ALLOCATION" not in line.upper():
            continue
        pairs = {k.upper(): v for k, v in _PAIR_RE.findall(line)}
        if all(k in pairs for k in FIELDS):
            try:
                return {k: float(pairs[k].replace(",", "")) for k in FIELDS}
            except ValueError:
                return None
        break
    m = list(_LEGACY_RE.finditer(text))
    if not m:
        return None
    try:
        return dict(zip(FIELDS, (float(x.replace(",", "")) for x in m[-1].groups())))
    except ValueError:
        return None


def split_thinking(text):
    """(reasoning, answer) from the thinking model's output.

    The 2507 chat template opens the think block in the prompt, so generated text is
    usually "<cot>...</think>\\n<answer>" (no opening tag). Handle an explicit opening tag
    too; if there is no </think>, generation truncated inside the block: everything is
    reasoning, answer is empty.
    """
    if "</think>" in text:
        reasoning, answer = text.split("</think>", 1)
        return reasoning.removeprefix("<think>").strip(), answer.strip()
    return text.removeprefix("<think>").strip(), ""
