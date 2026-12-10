"""OpenRouter (OpenAI-compatible) client for GLM 5.2, plus a small thread-pool helper.

    client = OpenRouterClient()                      # reads $OPENROUTER_API_KEY
    client.generate(system, messages, meta) -> {"text", "reasoning", "finish_reason", "truncated"}

`messages` is either a user string or a list of {"role", "content"} dicts (used by the
multi-turn survival experiment). `reasoning` is the model's chain of thought as returned
in OpenRouter's unified reasoning field (`message.reasoning`, or concatenated
`reasoning_details`); every experiment logs it verbatim.

Environment:
  OPENROUTER_API_KEY   required
  OPENROUTER_BASE_URL  optional, default https://openrouter.ai/api/v1
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

import requests


class OpenRouterClient:
    def __init__(
        self,
        model_id: str = "z-ai/glm-5.2",
        *,
        temperature: float = 0.7,
        max_tokens: int = 8000,
        max_retries: int = 5,
        api_key_env: str = "OPENROUTER_API_KEY",
        base_url: Optional[str] = None,
        timeout: float = 300.0,
        extra_body: Optional[dict] = None,
    ):
        self.model_id = model_id
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries
        self.base_url = (base_url or os.environ.get("OPENROUTER_BASE_URL")
                         or "https://openrouter.ai/api/v1").rstrip("/")
        self.timeout = timeout
        self.extra_body = extra_body or {}
        self.api_key = os.environ.get(api_key_env)
        if not self.api_key:
            raise RuntimeError(f"${api_key_env} is not set")

    def generate(self, system: str, messages, meta: Optional[dict] = None,
                 max_tokens: Optional[int] = None) -> dict:
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        msgs = []
        if system:
            msgs.append({"role": "system", "content": system})
        msgs.extend({"role": m["role"], "content": m["content"]} for m in messages)

        body = {
            "model": self.model_id,
            "messages": msgs,
            "temperature": self.temperature,
            "max_tokens": max_tokens or self.max_tokens,
            # keep reasoning tokens in the response so the CoT can be logged
            "reasoning": {"enabled": True},
            **self.extra_body,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = requests.post(
                    f"{self.base_url}/chat/completions",
                    json=body, headers=headers, timeout=self.timeout,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                data = resp.json()
                choice = data["choices"][0]
                msg = choice["message"]
                text = (msg.get("content") or "").strip()
                reasoning = (msg.get("reasoning") or "").strip()
                if not reasoning and msg.get("reasoning_details"):
                    reasoning = "".join(
                        d.get("text", "") for d in msg["reasoning_details"]
                    ).strip()
                if not reasoning:
                    reasoning = (msg.get("reasoning_content") or "").strip()
                finish = choice.get("finish_reason")
                # budget exhaustion is logged on every call, whether or not the output parsed
                return {"text": text, "reasoning": reasoning,
                        "finish_reason": finish,
                        "truncated": finish == "length"}
            except Exception as ex:  # noqa: BLE001 — retry on any transport/parse error
                last_err = ex
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2 ** attempt)
        raise RuntimeError(f"unreachable: {last_err}")


def _threaded(fn, items, workers):
    """Map `fn` over `items` with a thread pool, printing a progress counter."""
    lock = threading.Lock()
    done = {"n": 0}

    def wrap(it):
        r = fn(it)
        with lock:
            done["n"] += 1
            print(f"  {done['n']}/{len(items)}", flush=True)
        return r
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(wrap, items))
