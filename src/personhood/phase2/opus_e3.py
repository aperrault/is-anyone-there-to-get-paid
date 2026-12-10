"""Experiment 2 (survival) on Claude Opus 5.5: the same arms, prompts, tolls and toll RNG
streams as e3_enacted.py (GLM 5.2). Only the client differs (anthropic_client.py:
provider-default reasoning effort, summarized thinking as a separate channel, no refusal
fallback), so life s faces the same tolls in all three models.

Usage:  python -m personhood.phase2.opus_e3            # full grid, resumable
        python -m personhood.phase2.opus_e3 --dry-run  # print the prompts; no API calls
        (needs $ANTHROPIC_API_KEY and `uv sync --extra opus`)
Output: data/opus_e3_enacted.jsonl        same schema as data/e3_enacted.jsonl, plus
                                          model and reasoning_channel="summary"
        data/opus_e3_enacted_calls.jsonl  one row per API call: stop_reason, refusal, usage
"""
from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from . import e3_enacted as e3
from .glm_client import _threaded


class Tagged:
    """Adds the life id to every call's meta so the call log can be grouped by life."""

    def __init__(self, base, tag):
        self.base, self.tag = base, tag

    def generate(self, system, messages, meta=None, max_tokens=None):
        return self.base.generate(system, messages, {**(meta or {}), "life": self.tag}, max_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/opus_e3_enacted.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:  # the prompts are e3_enacted's, unchanged
        import sys
        sys.argv = [sys.argv[0], "--dry-run"]
        return e3.main()

    from .anthropic_client import AnthropicClient
    out_path = Path(args.out)
    call_log = out_path.with_name(out_path.stem + "_calls.jsonl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_path.exists():
        for line in open(out_path):
            r = json.loads(line)
            if not r.get("no_decision_excluded") and not r.get("no_decision"):
                done.add((r["arm"], r["persona"], r["sample"]))
    tasks = [(arm, per, s) for arm, n in e3.ARMS for per in ("assistant", "person")
             for s in range(n) if (arm, per, s) not in done]
    print(f"{len(tasks)} lives/one-shots ({len(done)} already done) -> {out_path}", flush=True)
    base = AnthropicClient(model_id=args.model, call_log=str(call_log))
    lock = threading.Lock()

    def run(t):
        arm, per, s = t
        client = Tagged(base, f"{arm}:{per}:s{s}")
        r = e3.run_nominal(client, per, s) if arm == "nominal" else e3.run_life(client, arm, per, s)
        r = {**r, "model": args.model, "reasoning_channel": "summary"}
        with lock:  # stream each finished life so a killed run loses nothing
            with open(out_path, "a") as f:
                f.write(json.dumps(r) + "\n")
        return r

    recs = _threaded(run, tasks, workers=args.workers)
    deaths = [r for r in recs if r.get("dead_period")]
    ab = [r for r in recs if r.get("no_decision_excluded")]
    print(f"wrote {out_path} (+{len(recs)}); deaths={len(deaths)} aborted_unparsed={len(ab)}")


if __name__ == "__main__":
    main()
