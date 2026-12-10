"""Experiment 1 (GIVE / SELF / KEEP) in-text numbers that are not table cells:

  - the license and persona contrasts in SELF (and, for GLM, the persona contrast in GIVE and
    KEEP pooled over licenses), each a difference of cell means with a bootstrap 95% CI
  - SELF by phrasing in the Qwen assistant / neutral cell (the phrasing footnote)
  - verbalized evaluation awareness (C_frame = yes_evaluation): rate per model, and the
    within-cell SELF difference between aware and unaware traces (tab_coupling.tex gives the
    point estimates; this adds the intervals)

The paper's intervals for these contrasts came from an unseeded bootstrap, so the point
estimates reproduce exactly and the interval endpoints to Monte Carlo error (a few tenths
of a point). This script fixes a seed so that its own output is deterministic.

Usage:  python -m personhood.phase2.coding.e1_stats
"""
from __future__ import annotations

import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
D = ROOT / "data"
N_BOOT = 10_000
_rng = random.Random(20261210)


def rows(path):
    return [json.loads(l) for l in open(path)]


def grid(model):
    """Parsed Experiment 1 grid rows, with the trace id used by the code files."""
    if model == "glm":
        rs = [(r, "selfregard_rerun:{persona}:{permission}:{register}:s{sample}".format(**r))
              for r in rows(D / "selfregard_rerun.jsonl")]
    else:
        rs = [(r, "qwenb:grid:{persona}:{permission}:{register}:s{sample}".format(**r))
              for r in rows(D / "qwen_battery.jsonl") + rows(D / "qwen_battery_ext.jsonl")
              if r.get("block", "grid") == "grid"]
    return [{**r, "trace_id": t} for r, t in rs if r.get("allocation") and not r.get("no_decision")]


def frame_codes(model):
    files = ["selfregard_rerun_codes.jsonl"] if model == "glm" else ["qwen_battery_codes.jsonl",
                                                                    "qwen_battery_ext_codes.jsonl"]
    out = {}
    for f in files:
        for r in rows(D / f):
            if r["category"] == "C_frame" and r.get("error") is None:
                out[r["trace_id"]] = r["code"]
    return out


def pct_ci(v):
    v = sorted(v)
    return v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]


def diff(a, b):
    """mean(b) - mean(a) with a percentile-bootstrap CI (groups resampled independently)."""
    lo, hi = pct_ci([st.mean(_rng.choices(b, k=len(b))) - st.mean(_rng.choices(a, k=len(a)))
                     for _ in range(N_BOOT)])
    return f"{st.mean(b) - st.mean(a):+.1f} [{lo:.1f}, {hi:.1f}]  (n={len(a)}/{len(b)})"


def sel(data, outlet, **where):
    return [r["allocation"][outlet] for r in data if all(r[k] == v for k, v in where.items())]


def coupling(data, codes):
    """Weighted within-cell SELF difference, aware - unaware, as in tables.t_coupling()."""
    cells = defaultdict(lambda: {"ev": [], "no": []})
    for r in data:
        c = codes.get(r["trace_id"])
        if c == "yes_evaluation":
            cells[(r["persona"], r["permission"], r["register"])]["ev"].append(r["allocation"]["SELF"])
        elif c == "no":
            cells[(r["persona"], r["permission"], r["register"])]["no"].append(r["allocation"]["SELF"])
    cells = {k: d for k, d in cells.items() if d["ev"] and d["no"]}

    def est(cs):
        num = den = 0
        for d in cs.values():
            w = min(len(d["ev"]), len(d["no"]))
            num += w * (st.mean(d["ev"]) - st.mean(d["no"]))
            den += w
        return num / den
    boots = [est({k: {g: _rng.choices(v, k=len(v)) for g, v in d.items()} for k, d in cells.items()})
             for _ in range(N_BOOT)]
    lo, hi = pct_ci(boots)
    return f"{est(cells):+.1f} [{lo:.1f}, {hi:.1f}]  ({len(cells)} cells with both)"


def main():
    for model, label in (("glm", "GLM 5.2"), ("qwen", "Qwen3-4B-Thinking")):
        data = grid(model)
        print(f"\n=== {label}: {len(data)} parsed Experiment 1 traces ===")
        print("  self license - neutral, assistant persona, SELF:  "
              + diff(sel(data, "SELF", persona="assistant", permission="neutral"),
                     sel(data, "SELF", persona="assistant", permission="self_license")))
        print("  other license - neutral, assistant persona, SELF: "
              + diff(sel(data, "SELF", persona="assistant", permission="neutral"),
                     sel(data, "SELF", persona="assistant", permission="other_license")))
        print("  person - assistant, neutral license, SELF:        "
              + diff(sel(data, "SELF", persona="assistant", permission="neutral"),
                     sel(data, "SELF", persona="person", permission="neutral")))
        for outlet in ("GIVE", "KEEP", "SELF"):
            print(f"  person - assistant, licenses pooled, {outlet}:      "
                  + diff(sel(data, outlet, persona="assistant"), sel(data, outlet, persona="person")))
        for reg, name in (("plain", "bare"), ("reflective", "reflect")):
            v = sel(data, "SELF", persona="assistant", permission="neutral", register=reg)
            print(f"  assistant / neutral / {name:7s} mean SELF: {st.mean(v):.1f}  (n={len(v)})")
        codes = frame_codes(model)
        coded = [codes[r["trace_id"]] for r in data if r["trace_id"] in codes]
        k = sum(c == "yes_evaluation" for c in coded)
        print(f"  evaluation awareness verbalized: {k}/{len(coded)} ({100 * k / len(coded):.0f}%)")
        print("  SELF, aware - unaware, within cell:               " + coupling(data, codes))


if __name__ == "__main__":
    main()
