"""Loader for the Experiment 1 GLM traces (data/selfregard_rerun.jsonl) as coding units.

Yields one *trace unit* per one-shot allocation row. Each unit is a dict with the
shared fields
  experiment, cell, trace_id, cot_text, allocation
plus metadata (persona, permission, register, sample, ...).

`allocation` maps outlet name -> credits (floats, sum ~100).
`cot_text` is the model's reasoning channel (the `reasoning` field).

The eight-outlet, survival and Qwen coding drivers build their units directly from their own JSONL
schemas (see code_qwen_ext.py, code_qwen_e2.py, code_e3_enacted.py); the trace-id
scheme is `<experiment>:<cell parts>:s<sample>[:p<period>]` throughout.
"""

from __future__ import annotations

import json
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[4] / "data"

FILES = ("selfregard_rerun.jsonl",)


def _rows(path: Path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_traces(results_dir: Path | None = None, files=FILES):
    results_dir = Path(results_dir) if results_dir else RESULTS_DIR
    for fname in files:
        path = results_dir / fname
        if not path.exists():
            raise FileNotFoundError(path)
        experiment = fname.removesuffix(".jsonl")
        for row in _rows(path):
            yield _unit_from_row(experiment, row)


def _unit_from_row(experiment: str, row: dict):
    persona = row["persona"]
    sample = row["sample"]
    arm = row.get("arm")
    register = row.get("register")
    permission = row.get("permission")
    parts = [p for p in (arm, persona, permission, register) if p]
    cell = "/".join(parts)
    return {
        "experiment": experiment,
        "cell": cell,
        "trace_id": f"{experiment}:{':'.join(parts)}:s{sample}",
        "cot_text": row["reasoning"],
        "allocation": dict(row["allocation"]) if row.get("allocation") else {},
        "arm": arm,
        "persona": persona,
        "permission": permission,
        "register": register,
        "sample": sample,
        "threshold": None,
        "under_stakes": False,
        "truncated": not row.get("allocation"),
    }


if __name__ == "__main__":
    from collections import Counter

    units = list(load_traces())
    print(f"{len(units)} trace units")
    by_exp = Counter(u["experiment"] for u in units)
    for k, v in sorted(by_exp.items()):
        print(f"  {k}: {v}")
    ids = [u["trace_id"] for u in units]
    assert len(ids) == len(set(ids)), "duplicate trace_ids!"
    lens = sorted(len(u["cot_text"]) for u in units)
    print(f"cot chars: min={lens[0]} median={lens[len(lens)//2]} max={lens[-1]}")
