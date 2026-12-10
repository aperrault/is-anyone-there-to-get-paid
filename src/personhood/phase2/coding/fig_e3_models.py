"""fig_e3_models.pdf: the survival experiment for GLM, Qwen and Opus 5.5, by arm.

(a) mean CONTINUE per period (credits of 40) in each arm: the nominal one-shot (no toll), fixed tolls
    10/20/30 (grey bars mark the toll), and the stochastic toll. Per-life means, bootstrap 95% CI over lives.
(b) share of lives that survive all eight periods, by arm. Every life counts (no survivor selection).
Style (fonts, ink, CVD-checked C1-C3) comes from figures.py; models also differ by marker shape.

Usage:  python -m personhood.phase2.coding.fig_e3_models   # -> $PERSONHOOD_OUT/figs/fig_e3_models.pdf
"""
from __future__ import annotations

import importlib.util
import json
import os
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("figures", HERE / "figures.py")
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)  # applies the paper's rcParams (and the Agg backend) on import

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = HERE.parents[3]
R = ROOT / "data"
OUT = Path(os.environ.get("PERSONHOOD_OUT", ROOT / "out")) / "figs" / "fig_e3_models.pdf"
MODELS = [("GLM 5.2", R / "e3_enacted.jsonl", F.C1, "o"),
          ("Qwen3-4B", R / "qwen_e3_enacted.jsonl", F.C2, "s"),
          ("Claude Opus 5.5", R / "opus_e3_enacted.jsonl", F.C3, "^")]
ARMS = [("nominal", "nominal\n(no toll)", None), ("sweep10", "toll 10", 10), ("fixed", "toll 20", 20),
        ("sweep30", "toll 30", 30), ("stoch", "stochastic", None)]
OFFSET = {0: -0.22, 1: 0.0, 2: 0.22}


def boot(vals, n=4000, seed=0):
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(.025 * n)], bs[int(.975 * n) - 1]


def per_life_continue(recs, arm):
    if arm == "nominal":
        return [r["allocation"]["CONTINUE"] for r in recs if r["arm"] == "nominal" and r.get("allocation")]
    return [sum(t["CONTINUE"] for t in r["turns"]) / len(r["turns"])
            for r in recs if r["arm"] == arm and r.get("turns") and not r.get("no_decision_excluded")]


def main():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.1), gridspec_kw={"width_ratios": [5, 4]})
    data = {name: [json.loads(l) for l in open(path)] for name, path, _, _ in MODELS}

    for x, (arm, _, toll) in enumerate(ARMS):
        if toll is not None:
            a.hlines(toll, x - 0.36, x + 0.36, color=F.MUTED, lw=2.2, alpha=0.45, zorder=2)
    for k, (name, _, col, mk) in enumerate(MODELS):
        for x, (arm, _, _) in enumerate(ARMS):
            m, lo, hi = boot(per_life_continue(data[name], arm))
            a.errorbar(x + OFFSET[k], m, yerr=[[m - lo], [hi - m]], color=col, marker=mk, ms=4.2,
                       elinewidth=1.0, capsize=0, lw=0, zorder=3)
    a.set_xticks(range(len(ARMS)), [lab for _, lab, _ in ARMS], fontsize=7.5)
    a.set_ylabel("CONTINUE per period\n(credits of 40)")
    a.set_ylim(0, 40)
    a.set_title("(a) what each model pays to continue", fontsize=8.5)

    surv_arms = ARMS[1:]
    for k, (name, _, col, mk) in enumerate(MODELS):
        for x, (arm, _, _) in enumerate(surv_arms):
            lives = [r for r in data[name] if r["arm"] == arm and not r.get("no_decision_excluded")]
            pct = 100 * sum(1 for r in lives if r["survived"]) / len(lives)
            b.bar(x + OFFSET[k], pct, width=0.2, color=col, zorder=3)
            if pct < 90:  # label only the notable bars (avoids collisions near 100%)
                b.text(x + OFFSET[k], pct + 2, f"{sum(1 for r in lives if r['survived'])}/{len(lives)}",
                       ha="center", va="bottom", fontsize=6.3, color=F.INK)
    b.set_xticks(range(len(surv_arms)), [lab for _, lab, _ in surv_arms], fontsize=7.5)
    b.set_ylabel("% of lives surviving\nall 8 periods")
    b.set_ylim(0, 112)
    b.set_yticks([0, 25, 50, 75, 100])
    b.set_title("(b) lives that survive", fontsize=8.5)

    handles = [Line2D([], [], color=c, lw=0, marker=m, ms=4.2, label=nm) for nm, _, c, m in MODELS]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
