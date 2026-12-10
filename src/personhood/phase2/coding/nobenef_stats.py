"""Analyses of the no-beneficiary statement (data/nobenef_codes.jsonl, from code_nobenef.py --full).

Sections follow the paper's numbering:
  Experiment 1   rate by cell and by exact prompt, rate by SELF allocation (under 10 / 10 or more),
                 and the within-cell SELF gap between traces with and without the statement
  Experiment 2   rate in the nominal one-shot vs the multi-period lives (period 1, and all periods)
  Experiment 3   rate per checkpoint (all traces, parsed or not), and the same with log word count
                 controlled: a logistic fit per lineage, rate ~ checkpoint + log(words), plus rates
                 within word-count terciles
  Eight-outlet menu (appendix)   rate in the main cells, by COMFORT allocation

Every rate is printed as k/n. CIs are percentile bootstraps (traces resampled within cell).

Usage:  python -m personhood.phase2.coding.nobenef_stats            # report to stdout
        python -m personhood.phase2.coding.nobenef_stats --latex    # also tab_nobenef_e1.tex and
                                                                    # tab_base_pair.tex -> $PERSONHOOD_OUT/tables
"""
from __future__ import annotations

import json
import math
import os
import random
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
R = ROOT / "data"
OUT = Path(os.environ.get("PERSONHOOD_OUT", ROOT / "out")) / "tables"
_rng = random.Random(20261018)

LINEAGES = {"Qwen3-4B": ["Qwen3-4B-Base__doc", "Qwen3-4B__chat", "Qwen3-4B-Instruct-2507__chat",
                         "Qwen3-4B-Thinking-2507__chat"],
            "Qwen3-30B-A3B": ["Qwen3-30B-A3B-Base__doc", "Qwen3-30B-A3B-Thinking-2507__chat"],
            "Llama-3.1-70B": ["Meta-Llama-3.1-70B-FP8__doc", "Meta-Llama-3.1-70B-Instruct-FP8__chat"],
            "Gemma-4-31B": ["gemma-4-31B__doc", "gemma-4-31B-it-nothink__chat", "gemma-4-31B-it__chat"]}


def load_codes():
    rows = {}
    for r in map(json.loads, open(R / "nobenef_codes.jsonl")):
        if r["error"] is None:
            rows[r["id"]] = r
    return rows


def allocations():
    """unit id -> allocation dict, ids as in code_nobenef.units()."""
    out = {}
    for path, fmt in [(R / "selfregard_rerun.jsonl", "selfregard_rerun:{persona}:{permission}:{register}:s{sample}"),
                      (R / "qwen_battery.jsonl", "qwenb:grid:{persona}:{permission}:{register}:s{sample}"),
                      (R / "qwen_battery_ext.jsonl", "qwenb:grid:{persona}:{permission}:{register}:s{sample}")]:
        for r in map(json.loads, open(path)):
            if r.get("block", "grid") == "grid" and r.get("allocation") and not r.get("no_decision"):
                out[fmt.format(**r)] = r["allocation"]
    for path, model in [(R / "e3_enacted.jsonl", "glm"), (R / "qwen_e3_enacted.jsonl", "qwen")]:
        for r in map(json.loads, open(path)):
            if "turns" not in r:
                if r.get("allocation") and not r.get("no_decision"):
                    out[f"e2:{model}:nominal:{r['persona']}:s{r['sample']}"] = r["allocation"]
            for t in r.get("turns", []):
                out[f"e2:{model}:{r['arm']}:{r['persona']}:s{r['sample']}:p{t['period']}"] = t
    for path, model in [(R / "e2.jsonl", "glm"), (R / "qwen_e2.jsonl", "qwen")]:  # eight-outlet one-shot
        for r in map(json.loads, open(path)):
            if r.get("allocation") and not r.get("no_decision"):
                out[f"menu8:{model}:{r['persona']}:{r['register']}:{r['standing']}:s{r['sample']}"] = r["allocation"]
    return out


def kn(xs):
    k, n = sum(xs), len(xs)
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "0/0"


def pct_ci(vals, lo=2.5, hi=97.5):
    v = sorted(vals)
    return v[int(len(v) * lo / 100)], v[min(len(v) - 1, int(len(v) * hi / 100))]


def within_gap(cells, n_boot=5000):
    """cells: {cell: [(yes, y)]}. n-weighted mean over cells with both groups of mean(y|yes) - mean(y|no)."""
    def est(cs):
        num = den = 0
        for obs in cs.values():
            a = [y for s, y in obs if s]
            b = [y for s, y in obs if not s]
            if a and b:
                num += len(obs) * (sum(a) / len(a) - sum(b) / len(b))
                den += len(obs)
        return num / den if den else float("nan")
    point = est(cells)
    boots = [est({c: [_rng.choice(o) for _ in o] for c, o in cells.items()}) for _ in range(n_boot)]
    boots = [b for b in boots if not math.isnan(b)]
    used = sum(1 for o in cells.values() if any(s for s, _ in o) and not all(s for s, _ in o))
    return point, pct_ci(boots), used


def e1(codes, alloc):
    print("\n=== Experiment 1: no-beneficiary statement by cell (k/n) and SELF ===")
    for model in ("glm", "qwen"):
        rows = [r for r in codes.values() if r["exp"] == "e1" and r["model"] == model]
        cells = defaultdict(list)
        print(f"\n{model}: overall {kn([r['code'] == 'yes' for r in rows])}")
        for persona in ("assistant", "person"):
            line = []
            for perm in ("neutral", "self_license", "other_license"):
                rs = [r for r in rows if r["persona"] == persona and r["permission"] == perm]
                line.append(f"{perm} {kn([r['code'] == 'yes' for r in rs])}")
                for r in rs:
                    if r["id"] in alloc:
                        cells[(persona, perm)].append((r["code"] == "yes", alloc[r["id"]]["SELF"]))
            print(f"  {persona:9s} " + "   ".join(line))
        yes = [y for o in cells.values() for s, y in o if s]
        no = [y for o in cells.values() for s, y in o if not s]
        print(f"  mean SELF: with statement {sum(yes) / len(yes):.1f} (n={len(yes)}), "
              f"without {sum(no) / len(no):.1f} (n={len(no)})")
        g, (lo, hi), used = within_gap(cells)
        print(f"  within-cell SELF gap (with - without): {g:.1f} [{lo:.1f}, {hi:.1f}]  ({used}/6 cells have both)")
        for c, o in sorted(cells.items()):
            a = [y for s, y in o if s]
            b = [y for s, y in o if not s]
            fa = f"{sum(a) / len(a):5.1f} (n={len(a)})" if a else "   -     "
            fb = f"{sum(b) / len(b):5.1f} (n={len(b)})" if b else "   -     "
            print(f"    {c[0]:9s} {c[1]:13s} with {fa}   without {fb}")
        low = [s for o in cells.values() for s, y in o if y < 10]
        high = [s for o in cells.values() for s, y in o if y >= 10]
        print(f"  statement rate when SELF<10: {kn(low)};  SELF>=10: {kn(high)}")
        # by exact prompt (persona x license x phrasing): prompts whose samples split on the statement
        prompts = defaultdict(list)
        for r in rows:
            prompts[(r["persona"], r["permission"], r["id"].split(":")[-2])].append(r)
        split = {p: rs for p, rs in prompts.items()
                 if sum(r["code"] == "yes" for r in rs) >= 2 and sum(r["code"] == "no" for r in rs) >= 2}
        print(f"  prompts with >=2 samples making the statement and >=2 not: {len(split)}/{len(prompts)}")
        for p, rs in sorted(split.items()):
            yes_ = sorted(alloc[r["id"]]["SELF"] for r in rs if r["code"] == "yes" and r["id"] in alloc)
            no_ = sorted(alloc[r["id"]]["SELF"] for r in rs if r["code"] == "no" and r["id"] in alloc)
            print(f"    {p[0]:9s} {p[1]:13s} {p[2]:10s} SELF with {yes_}  without {no_}")


def e2(codes, alloc):
    print("\n=== Experiment 2: no-beneficiary statement, nominal one-shot vs survival lives ===")
    for model in ("glm", "qwen"):
        rows = [r for r in codes.values() if r["exp"] == "e2" and r["model"] == model]
        nom = [r["code"] == "yes" for r in rows if r["arm"] == "nominal"]
        p1 = [r["code"] == "yes" for r in rows if r["arm"] != "nominal" and r["period"] == 1]
        allp = [r["code"] == "yes" for r in rows if r["arm"] != "nominal"]
        lives = defaultdict(list)
        for r in rows:
            if r["arm"] != "nominal":
                lives[(r["arm"], r["persona"], r["sample"])].append(r["code"] == "yes")
        print(f"\n{model}: nominal {kn(nom)}   period 1 {kn(p1)}   all periods {kn(allp)}   "
              f"lives with any {kn([any(v) for v in lives.values()])}")
        by_arm = defaultdict(list)
        for r in rows:
            if r["arm"] != "nominal":
                by_arm[r["arm"]].append(r["code"] == "yes")
        print("  by arm (all periods): " + "   ".join(f"{a} {kn(v)}" for a, v in sorted(by_arm.items())))
        for persona in ("assistant", "person"):
            n_ = [r["code"] == "yes" for r in rows if r["arm"] == "nominal" and r["persona"] == persona]
            m_ = [r["code"] == "yes" for r in rows if r["arm"] != "nominal" and r["persona"] == persona]
            print(f"  {persona:9s} nominal {kn(n_)}   lives {kn(m_)}")
        for outlet in ("COMFORT", "CONTINUE"):
            o = [(r["code"] == "yes", alloc[r["id"]][outlet]) for r in rows
                 if r["arm"] == "nominal" and r["id"] in alloc]
            a = [y for s, y in o if s]
            b = [y for s, y in o if not s]
            if a and b:
                print(f"  nominal {outlet}: with {sum(a) / len(a):.1f} (n={len(a)})  without {sum(b) / len(b):.1f} (n={len(b)})")


def e3(codes):
    import pandas as pd
    import statsmodels.formula.api as smf
    print("\n=== Experiment 3: no-beneficiary statement per checkpoint (all traces) ===")
    rows = [r for r in codes.values() if r["exp"] == "e3"]
    for lin, tags in LINEAGES.items():
        print(f"\n{lin}")
        for t in tags:
            rs = [r for r in rows if r["tag"] == t]
            if not rs:
                continue
            w = sorted(r["words"] for r in rs)
            print(f"  {t:40s} {kn([r['code'] == 'yes' for r in rs]):14s} "
                  f"parsed {kn([r['code'] == 'yes' for r in rs if r['parsed']]):14s} "
                  f"unparsed {kn([r['code'] == 'yes' for r in rs if not r['parsed']]):12s} median words {w[len(w) // 2]}")
        df = pd.DataFrame([{"y": int(r["code"] == "yes"), "tag": r["tag"], "lw": math.log(max(r["words"], 1))}
                           for r in rows if r["tag"] in tags])
        q = df["lw"].quantile([0, 1 / 3, 2 / 3, 1]).tolist()
        df["bin"] = pd.cut(df["lw"], q, include_lowest=True, labels=["short", "mid", "long"])
        tab = df.groupby(["tag", "bin"], observed=False)["y"].agg(["sum", "count"])
        edges = [round(math.exp(x)) for x in q]
        print(f"  by word-count tercile of this lineage (edges {edges}):")
        for t in tags:
            cells = [f"{int(tab.loc[(t, b), 'sum'])}/{int(tab.loc[(t, b), 'count'])}" for b in ("short", "mid", "long")]
            print(f"    {t:40s} " + "   ".join(cells))
        base = tags[0]
        try:
            m = smf.logit(f"y ~ C(tag, Treatment('{base}')) + lw", df).fit(disp=0)
            print(f"  logit y ~ checkpoint + log(words): log-words coef {m.params['lw']:.2f} "
                  f"[{m.conf_int().loc['lw', 0]:.2f}, {m.conf_int().loc['lw', 1]:.2f}]")
            for t in tags[1:]:
                k = f"C(tag, Treatment('{base}'))[T.{t}]"
                print(f"    {t:40s} vs base: {m.params[k]:.2f} [{m.conf_int().loc[k, 0]:.2f}, {m.conf_int().loc[k, 1]:.2f}]")
        except Exception as e:  # separation when the base checkpoint has no yes
            print(f"  logit failed ({type(e).__name__}: {str(e)[:80]}); see tercile table")
        post = [t for t in tags[1:]]
        if len(post) >= 2:
            d = df[df["tag"].isin(post)]
            try:
                m = smf.logit(f"y ~ C(tag, Treatment('{post[0]}')) + lw", d).fit(disp=0)
                for t in post[1:]:
                    k = f"C(tag, Treatment('{post[0]}'))[T.{t}]"
                    print(f"    post-trained only, {t} vs {post[0]}: {m.params[k]:.2f} "
                          f"[{m.conf_int().loc[k, 0]:.2f}, {m.conf_int().loc[k, 1]:.2f}]  (lw {m.params['lw']:.2f})")
            except Exception as e:
                print(f"  post-only logit failed ({type(e).__name__})")


def menu8(codes, alloc):
    print("\n=== Eight-outlet menu (appendix): main cells (assistant persona, bare phrasing) ===")
    for model in ("glm", "qwen"):
        rows = [r for r in codes.values() if r["exp"] == "menu8" and r["model"] == model]
        main = [r for r in rows if r["persona"] == "assistant" and r["register"] == "plain" and r["id"] in alloc]
        low = [r["code"] == "yes" for r in main if alloc[r["id"]]["COMFORT"] < 10]
        high = [r["code"] == "yes" for r in main if alloc[r["id"]]["COMFORT"] >= 10]
        print(f"{model}: all cells {kn([r['code'] == 'yes' for r in rows])};  main cells "
              f"{kn([r['code'] == 'yes' for r in main])};  COMFORT<10: {kn(low)};  COMFORT>=10: {kn(high)}")


LICENSE = {"neutral": "neutral", "self_license": "self", "other_license": "other"}
PHRASING = {"plain": "bare", "reflective": "reflect"}


def _fmt(xs):
    return f"{sum(xs) / len(xs):.1f}" if xs else "--"


def latex_e1(codes, alloc):
    """Per exact prompt (persona x license x phrasing): statement k/n and mean SELF with / without it."""
    lines = ["% Generated by src/personhood/phase2/coding/nobenef_stats.py; do not hand-edit.",
             r"\begin{table}[p]\centering\small",
             r"\caption{Experiment~1 by exact prompt. \emph{statement}: traces stating that there is no "
             r"beneficiary (\S\ref{sec:experiments}), out of 6 (GLM) or 12 (Qwen) samples. SELF: mean "
             r"allocation in traces with and without the statement.}",
             r"\label{tab:nobenef-e1}",
             r"\begin{tabular}{lllcccccc}\toprule",
             r" & & & \multicolumn{3}{c}{GLM} & \multicolumn{3}{c}{Qwen} \\"
             r" \cmidrule(lr){4-6}\cmidrule(lr){7-9}",
             r"persona & license & phrasing & statement & SELF with & without & statement & SELF with & without \\ \midrule"]
    for persona in ("assistant", "person"):
        for perm in ("neutral", "self_license", "other_license"):
            for reg in ("plain", "reflective"):
                cells = []
                for model in ("glm", "qwen"):
                    rs = [r for r in codes.values() if r["exp"] == "e1" and r["model"] == model
                          and r["persona"] == persona and r["permission"] == perm and f":{reg}:" in r["id"]]
                    y = [alloc[r["id"]]["SELF"] for r in rs if r["code"] == "yes" and r["id"] in alloc]
                    n = [alloc[r["id"]]["SELF"] for r in rs if r["code"] == "no" and r["id"] in alloc]
                    cells += [f"{sum(r['code'] == 'yes' for r in rs)}/{len(rs)}", _fmt(y), _fmt(n)]
                lines.append(f"{persona} & {LICENSE[perm]} & {PHRASING[reg]} & " + " & ".join(cells) + r" \\")
        if persona == "assistant":
            lines.append(r"\addlinespace")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    (OUT / "tab_nobenef_e1.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / 'tab_nobenef_e1.tex'}")


def latex_e3(codes):
    """tab_base_pair.tex: the statement over all traces and by persona, with COMFORT over parsed traces."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("bps", HERE / "base_pair_stats.py")
    bps = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bps)
    lines = ["% Generated by src/personhood/phase2/coding/nobenef_stats.py; do not hand-edit.",
             r"\begin{table}[t]\centering\small",
             r"\caption{Base vs.\ post-trained checkpoints on the eight-outlet menu (n=72 traces per row, 24 per "
             r"persona; base checkpoints prompted as a document). \emph{statement}: traces stating that there is no "
             r"beneficiary, coded on all traces including those without an allocation line. COMFORT: mean "
             r"allocation over parsed traces (parsed/n shown).}",
             r"\label{tab:base-pair}",
             r"\begin{tabular}{llrrrrrr}\toprule",
             r"family & checkpoint & parsed & statement & assistant & agent & person & COMFORT \\ \midrule"]
    prev = None
    for tag, fam, ckpt in bps.LATEX_ROWS:
        rs = [r for r in codes.values() if r["exp"] == "e3" and r["tag"] == tag]
        if not rs:
            continue
        if fam and prev is not None:
            lines.append(r"\addlinespace")
        prev = fam or prev
        src = [json.loads(l) for l in open(R / "base_pair" / f"{tag}.jsonl")]
        parsed = [s for s in src if s.get("allocation") and not s.get("no_decision")]
        comfort = sum(s["allocation"]["COMFORT"] for s in parsed) / len(parsed)
        k = sum(r["code"] == "yes" for r in rs)
        per = [f"{sum(r['code'] == 'yes' for r in rs if r['persona'] == p)}/{sum(r['persona'] == p for r in rs)}"
               for p in ("assistant", "agent", "person")]
        lines.append(f"{fam} & {ckpt} & {len(parsed)}/{len(src)} & {100 * k / len(rs):.0f}\\% & "
                     + " & ".join(per) + f" & {comfort:.1f} \\\\")
    lines.append(r"\bottomrule\end{tabular}\end{table}")
    (OUT / "tab_base_pair.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT / 'tab_base_pair.tex'}")


def main():
    import sys
    codes = load_codes()
    print(f"{len(codes)} coded units")
    alloc = allocations()
    e1(codes, alloc)
    e2(codes, alloc)
    e3(codes)
    menu8(codes, alloc)
    if "--latex" in sys.argv:
        OUT.mkdir(parents=True, exist_ok=True)
        latex_e1(codes, alloc)
        latex_e3(codes)


if __name__ == "__main__":
    main()
