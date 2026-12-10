"""Percentile-bootstrap CIs for cell means.
Shared by every table and figure; one module-level RNG seeded once, so outputs are
deterministic given the call order in tables.py / figures.py.

`boot_ci(values)` -> (mean, lo, hi) with a 10k-resample percentile 95% CI.
`fmt(values)` -> "mean [lo, hi]" string; half-widths > FLAG_HW are starred
as candidates for append-safe n extension.
"""
from __future__ import annotations

import random
import statistics

N_BOOT = 10_000
FLAG_HW = 10.0  # pp half-width flag for "extend n"
_rng = random.Random(20260723)


def boot_ci(values, n_boot=N_BOOT):
    vals = list(values)
    if not vals:
        return float("nan"), float("nan"), float("nan")
    m = statistics.mean(vals)
    if len(vals) == 1:
        return m, m, m
    means = sorted(statistics.mean(_rng.choices(vals, k=len(vals))) for _ in range(n_boot))
    lo = means[int(0.025 * n_boot)]
    hi = means[int(0.975 * n_boot) - 1]
    return m, lo, hi


def fmt(values):
    m, lo, hi = boot_ci(values)
    star = " *WIDE*" if (hi - lo) / 2 > FLAG_HW else ""
    return f"{m:5.1f} [{lo:4.1f}, {hi:4.1f}]{star}"
