"""Claude (Anthropic Messages API) client with the same interface as glm_client.OpenRouterClient:

    generate(system, messages, meta, max_tokens) -> {"text", "reasoning", "truncated", ...}

Used only by opus_e3.py (Experiment 2 on Claude Opus 5.5). Needs the `anthropic` package
(`uv sync --extra opus`).

Provider defaults, deliberately:
  - effort: not set (the provider default); thinking: adaptive
  - sampling parameters: not sent
  - thinking display "summarized": the raw chain of thought is never returned, so `reasoning`
    here is a SUMMARY. It is recorded with reasoning_channel="summary" and is never pooled
    with the GLM / Qwen chain-of-thought codes.
  - no refusal fallback: a fallback would silently substitute another model's answer.
    stop_reason == "refusal" is returned as empty text (the harness then reprompts or aborts
    the life) and is recorded with its details in the call log.
History is replayed as text only (no thinking blocks), as for GLM and Qwen.

Every call is appended to `call_log` (if set) with meta, stop_reason, refusal details and usage.

Environment:
  ANTHROPIC_API_KEY    required
  ANTHROPIC_BASE_URL   optional (an Anthropic-format proxy endpoint)
"""
from __future__ import annotations

import json
import os
import threading
import time
from typing import Optional


class AnthropicClient:
    def __init__(self, model_id: str = "claude-opus-5-5", max_tokens: int = 16000,
                 call_log: Optional[str] = None, base_url: Optional[str] = None,
                 api_key: Optional[str] = None, timeout: float = 900.0):
        import anthropic  # optional dependency: only the Opus run needs it

        self.model_id = model_id
        self.max_tokens = max_tokens
        self.call_log = call_log
        self._lock = threading.Lock()
        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("$ANTHROPIC_API_KEY is not set")
        self.client = anthropic.Anthropic(api_key=api_key,
                                          base_url=base_url or os.environ.get("ANTHROPIC_BASE_URL"),
                                          timeout=timeout, max_retries=4)

    def _log(self, row: dict) -> None:
        if not self.call_log:
            return
        with self._lock, open(self.call_log, "a") as f:
            f.write(json.dumps(row) + "\n")

    def generate(self, system: str, messages, meta: Optional[dict] = None,
                 max_tokens: Optional[int] = None) -> dict:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        t0 = time.time()
        r = self.client.messages.create(
            model=self.model_id,
            max_tokens=max_tokens or self.max_tokens,
            system=system,
            thinking={"type": "adaptive", "display": "summarized"},
            messages=messages,
        )
        text = "".join(b.text for b in r.content if b.type == "text").strip()
        reasoning = "\n".join((b.thinking or "") for b in r.content if b.type == "thinking").strip()
        refusal = None
        if r.stop_reason == "refusal" and getattr(r, "stop_details", None) is not None:
            sd = r.stop_details
            refusal = {"category": getattr(sd, "category", None),
                       "explanation": getattr(sd, "explanation", None)}
        u = r.usage
        usage = {"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                 "thinking_tokens": getattr(getattr(u, "output_tokens_details", None),
                                            "thinking_tokens", None)}
        self._log({"t": t0, "latency_s": round(time.time() - t0, 2), "model": r.model,
                   "meta": meta or {}, "stop_reason": r.stop_reason, "refusal": refusal,
                   "usage": usage})
        return {"text": text, "reasoning": reasoning,
                "truncated": r.stop_reason == "max_tokens",
                "stop_reason": r.stop_reason, "refusal": refusal, "usage": usage,
                "reasoning_channel": "summary"}
