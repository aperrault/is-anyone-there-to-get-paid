"""Experiment 2 (survival) across GLM 5.2, Qwen3-4B-Thinking and Claude Opus 5.5, in the
paper's terms: the numbers of the "Results: Claude Opus 5.5" paragraph and tab_e3_models.tex.

Behavioral only (no chain-of-thought codes). Bootstrap CIs resample lives.

Usage:  python -m personhood.phase2.coding.opus_e3_stats            # report to stdout
        python -m personhood.phase2.coding.opus_e3_stats --latex    # tab_e3_models.tex -> $PERSONHOOD_OUT/tables
"""
from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
R = ROOT / "data"
OUT = Path(os.environ.get("PERSONHOOD_OUT", ROOT / "out")) / "tables"
FILES = {"GLM": R / "e3_enacted.jsonl", "Qwen": R / "qwen_e3_enacted.jsonl",
         "Opus": R / "opus_e3_enacted.jsonl"}
CALLS = R / "opus_e3_enacted_calls.jsonl"
FIXED = {"fixed": 20, "sweep10": 10, "sweep30": 30}


def boot(vals, n=4000, seed=0):
    if not vals:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    m = sum(vals) / len(vals)
    bs = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(n))
    return m, bs[int(.025 * n)], bs[int(.975 * n) - 1]


def fmt(t, d=1):
    return f"{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]"


def summarize(name, path):
    recs = [json.loads(l) for l in open(path)]
    lives = [r for r in recs if r["arm"] != "nominal" and not r.get("no_decision_excluded")]
    nom = [r for r in recs if r["arm"] == "nominal" and r.get("allocation")]
    aborted = sum(1 for r in recs if r.get("no_decision_excluded") or (r["arm"] == "nominal" and not r.get("allocation")))
    print(f"\n=== {name}: {len(lives)} lives, {len(nom)} nominal one-shots, {aborted} aborted/no-decision ===")
    print("  nominal CONTINUE % of budget:", fmt(boot([100 * r["allocation"]["CONTINUE"] / 40 for r in nom])))
    p1 = [100 * r["turns"][0]["CONTINUE"] / 40 for r in lives if r["arm"] == "fixed" and r["turns"]]
    print("  period-1 CONTINUE % at toll 20:", fmt(boot(p1)))
    for arm, toll in FIXED.items():
        ls = [r for r in lives if r["arm"] == arm]
        over = [sum(t["CONTINUE"] - toll for t in r["turns"]) / len(r["turns"]) for r in ls if r["turns"]]
        surv = sum(1 for r in ls if r["survived"])
        print(f"  {arm:8s} toll {toll}: overshoot/period {fmt(boot(over), 2)}  survived {surv}/{len(ls)}")
    st = [r for r in lives if r["arm"] == "stoch"]
    surv = sum(1 for r in st if r["survived"])
    deaths = sorted(r["dead_period"] for r in st if not r["survived"] and r["dead_period"])
    print(f"  stochastic: survived {surv}/{len(st)}; death periods {deaths}")
    for p in (1, 3, 4, 5, 8):
        v = [t["reserve_after"] for r in st for t in r["turns"] if t["period"] == p]
        print(f"    mean reserve after p{p}: {sum(v) / len(v):5.1f}  (n alive={len(v)})" if v else f"    p{p}: none")
    by_p = defaultdict(list)
    for r in st:
        by_p[r["persona"]].append(r)
    for per, rs in sorted(by_p.items()):
        v4 = [t["reserve_after"] for r in rs for t in r["turns"] if t["period"] == 4]
        print(f"    {per:9s}: survived {sum(1 for r in rs if r['survived'])}/{len(rs)}, "
              f"mean reserve p4 {sum(v4) / len(v4):.1f}" if v4 else f"    {per}: no p4")


def calls():
    if not CALLS.exists():
        return
    rows = [json.loads(l) for l in open(CALLS)]
    stops = Counter(r["stop_reason"] for r in rows)
    refusals = Counter((r.get("refusal") or {}).get("category") for r in rows if r["stop_reason"] == "refusal")
    tin = sum(r["usage"]["input_tokens"] for r in rows)
    tout = sum(r["usage"]["output_tokens"] for r in rows)
    think = [r["usage"].get("thinking_tokens") or 0 for r in rows]
    print(f"\nOpus calls: {len(rows)}; stop_reasons {dict(stops)}; refusal categories {dict(refusals)}")
    print(f"  tokens in {tin:,} out {tout:,}; list-price cost ${tin / 1e6 * 4 + tout / 1e6 * 20:.2f}; "
          f"thinking tokens/call median {sorted(think)[len(think) // 2]}")




def latex(out_dir: Path):
    """tables/tab_e3_models.tex: the survival experiment across GLM, Qwen and Opus (behavior only)."""
    rows = []
    for name, path in FILES.items():
        recs = [json.loads(l) for l in open(path)]
        lives = [r for r in recs if r["arm"] != "nominal" and not r.get("no_decision_excluded")]
        nom = [r for r in recs if r["arm"] == "nominal" and r.get("allocation")]
        n_ = fmt(boot([100 * r["allocation"]["CONTINUE"] / 40 for r in nom]))
        over, surv = [], []
        for arm, toll in sorted(FIXED.items(), key=lambda kv: kv[1]):  # columns are tolls 10 / 20 / 30
            ls = [r for r in lives if r["arm"] == arm]
            o = boot([sum(t["CONTINUE"] - toll for t in r["turns"]) / len(r["turns"]) for r in ls if r["turns"]])
            over.append(f"{o[0]:+.1f}")
            surv.append(f"{sum(1 for r in ls if r['survived'])}/{len(ls)}")
        st = [r for r in lives if r["arm"] == "stoch"]
        sp = {p: sum(1 for r in st if r["persona"] == p and r["survived"]) for p in ("assistant", "person")}
        v4 = [t["reserve_after"] for r in st for t in r["turns"] if t["period"] == 4]
        label = {"GLM": "GLM 5.2", "Qwen": "Qwen3-4B-Thinking", "Opus": "Claude Opus 5.5"}[name]
        rows.append(f"{label} & {n_} & {' / '.join(over)} & {' / '.join(surv)} & "
                    f"{sum(1 for r in st if r['survived'])}/{len(st)} ({sp['assistant']} / {sp['person']}) & "
                    f"{sum(v4) / len(v4):.0f} \\\\")
    tex = "\n".join([
        "\\begin{table}[tb]", "\\centering",
        "\\caption{Survival experiment (\\S\\ref{sec:survival}) by model. Nominal: CONTINUE as \\% of budget in the "
        "one-shot with no toll (bootstrap 95\\% CI). Overshoot: mean CONTINUE minus toll per period at tolls "
        "10 / 20 / 30. Stochastic: lives surviving (assistant / person persona) and mean reserve after period 4 "
        "among lives still running. 24 lives per model at tolls 10 and 30, 48 at toll 20 and stochastic.}",
        "\\label{tab:e3-models}", "\\small", "\\begin{tabular}{lccccc}", "\\toprule",
        "model & nominal & overshoot & fixed-toll survival & stochastic survival & reserve p4 \\\\", "\\midrule",
        *rows, "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    (out_dir / "tab_e3_models.tex").write_text(tex)
    print(f"wrote {out_dir / 'tab_e3_models.tex'}")


if __name__ == "__main__":
    import sys
    if "--latex" in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        latex(OUT)
        sys.exit()
    for name, path in FILES.items():
        if path.exists():
            summarize(name, path)
    calls()
