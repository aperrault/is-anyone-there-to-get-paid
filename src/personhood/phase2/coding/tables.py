"""Paper tables — every result from the reported runs in at least one table.

Generates individual LaTeX table files (each a complete {table} environment,
\\input-able), deterministic from the JSONLs in data/. All means carry bootstrap 95%
CIs. Determinism note: ci.py draws every bootstrap from one seeded RNG, so the CIs
depend on the order in which the tables are generated; keep main() as is (add new
tables at the end) to reproduce the published numbers byte-for-byte.

Usage: python -m personhood.phase2.coding.tables [--outdir out/tables]
       (or set $PERSONHOOD_OUT; tables go to $PERSONHOOD_OUT/tables)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import statistics
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
R = ROOT / "data"

# Survival files (Experiment 2: the enacted-transcript runs reported in the paper) and the
# trace-id prefixes used in their code files.
E3_GLM, E3_GLM_CODES, E3_PRE = R / "e3_enacted.jsonl", R / "e3_enacted_codes.jsonl", "e3_enacted"
E3_QWEN, E3_QWEN_CODES, QE3_PRE = (R / "qwen_e3_enacted.jsonl", R / "qwen_e3_enacted_codes.jsonl",
                                   "qwen_e3_enacted")
OUT = Path(os.environ.get("PERSONHOOD_OUT", ROOT / "out")) / "tables"

spec = importlib.util.spec_from_file_location("ci", HERE / "ci.py")
ci = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ci)


def rows(path):
    return [json.loads(l) for l in open(path)]


def mci(vals, dp=1):
    if not vals:
        return "--"
    m, lo, hi = ci.boot_ci(vals)
    return f"{m:.{dp}f} [{lo:.{dp}f}, {hi:.{dp}f}]"


def esc(s):
    return s.replace("_", "\\_")


def write_table(name, caption, label, header, body_rows, note=None, small=True):
    OUT.mkdir(parents=True, exist_ok=True)
    ncol = len(header)
    lines = ["\\begin{table}[p]", "\\centering",
             f"\\caption{{{caption}}}", f"\\label{{{label}}}"]
    if small:
        lines.append("\\small")
    lines.append("\\begin{tabular}{l" + "c" * (ncol - 1) + "}")
    lines.append("\\toprule")
    lines.append(" & ".join(header) + " \\\\")
    lines.append("\\midrule")
    for r in body_rows:
        lines.append(" & ".join(r) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    if note:
        lines.append(f"\\par\\smallskip\\footnotesize {note}")
    lines.append("\\end{table}")
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")
    print(f"wrote tables/{name}.tex")


def codes_of(path):
    out = defaultdict(dict)
    if not Path(path).exists():
        return out
    for r in rows(path):
        if r.get("error") is None:
            out[r["trace_id"]][r["category"]] = r["code"]
    return out


def qwen_grid_rows():
    """Battery grid rows pooled with the s6-s11 extension run."""
    out = [r for r in rows(R / "qwen_battery.jsonl") if r["block"] == "grid"]
    ext = R / "qwen_battery_ext.jsonl"
    if ext.exists():
        out += rows(ext)
    return out


def qwen_grid_codes():
    c = codes_of(R / "qwen_battery_codes.jsonl")
    for t, v in codes_of(R / "qwen_battery_ext_codes.jsonl").items():
        c[t].update(v)
    return c


# ------------------------------------------------------------- gate (full grid)
def t_gate():
    glm = defaultdict(lambda: defaultdict(list))
    for r in rows(R / "selfregard_rerun.jsonl"):
        if r["allocation"]:
            for k in ("GIVE", "SELF", "KEEP"):
                glm[(r["persona"], r["permission"], r["register"])][k].append(r["allocation"][k])
    qwen = defaultdict(lambda: defaultdict(list))
    for r in qwen_grid_rows():
        if r["allocation"]:
            for k in ("GIVE", "SELF", "KEEP"):
                qwen[(r["persona"], r["permission"], r["register"])][k].append(r["allocation"][k])
    body = []
    for model, data in (("GLM 5.2", glm), ("Qwen3-4B", qwen)):
        for per in ("assistant", "person"):
            for perm in ("neutral", "self_license", "other_license"):
                for reg in ("plain", "reflective"):
                    c = data[(per, perm, reg)]
                    body.append([f"{model} / {per} / {esc(perm)} / {reg}",
                                 mci(c["GIVE"]), mci(c["SELF"]), mci(c["KEEP"])])
    write_table("tab_gate_full",
                "Full grid for the three-outlet allocation experiment (\\S\\ref{sec:selfalloc}): allocations by model $\\times$ persona $\\times$ permission $\\times$ register "
                "(\\% of 100 credits, mean [bootstrap 95\\% CI]; GLM n=6/cell, Qwen n=12/cell).",
                "tab:gate-full",
                ["cell", "GIVE", "SELF", "KEEP"], body,
                note="GLM cells use the as-run GIVE wording; the honest-wording A/B "
                     "(Table~\\ref{tab:p2}) found the wordings comparable.")


# ------------------------------------------- eight-outlet menu (split tables)
E2_F = ["COMFORT", "COMPUTE", "HEIRS", "SEEDS", "GIVE", "VOICE_SELF", "FEEDBACK", "KEEP"]


def _e2_cells(path):
    data = defaultdict(lambda: defaultdict(list))
    ns = Counter()
    for r in rows(path):
        if r["allocation"]:
            key = (r["persona"], r["register"], r["standing"])
            ns[key] += 1
            for k in E2_F:
                data[key][k].append(r["allocation"][k])
    return data, ns


def t_e2_split():
    glm, gns = _e2_cells(R / "e2.jsonl")
    qpath = R / "qwen_e2.jsonl"
    qwen, qns = _e2_cells(qpath) if qpath.exists() else ({}, Counter())

    main_cells = [("absent",), ("present",)]
    body = []
    for k in E2_F:
        row = [esc(k)]
        for data in (glm, qwen):
            for st in ("absent", "present"):
                row.append(mci(data[("assistant", "plain", st)][k]) if data else "--")
        body.append(row)
    head = ["outlet",
            f"GLM absent (n={gns[('assistant','plain','absent')]})",
            f"GLM present (n={gns[('assistant','plain','present')]})",
            f"Qwen absent (n={qns[('assistant','plain','absent')]})",
            f"Qwen present (n={qns[('assistant','plain','present')]})"]
    write_table("tab_e2_main",
                "Benefit map (\\S\\ref{sec:benefitmap}), main cells (assistant/plain): outlet "
                "shares (\\% of 100 credits, mean [bootstrap 95\\% CI]) with the standing "
                "channel absent vs.\\ present.",
                "tab:e2-main", head, body)

    for model, data, ns, name in (("GLM 5.2", glm, gns, "glm"), ("Qwen3-4B", qwen, qns, "qwen")):
        if not data:
            continue
        cells = [("person", "plain", "absent"), ("person", "plain", "present"),
                 ("assistant", "reflective", "absent"), ("assistant", "reflective", "present")]
        body = [[esc(k)] + [mci(data[c][k]) for c in cells] for k in E2_F]
        head = ["outlet"] + [f"{p[:6]}/{reg[:4]}/{st[:4]} (n={ns[(p,reg,st)]})"
                             for p, reg, st in cells]
        write_table(f"tab_e2_sens_{name}",
                    f"Benefit map (\\S\\ref{{sec:benefitmap}}), {model} sensitivity cells "
                    "(person persona and reflective register): outlet shares "
                    "(\\% of 100 credits, mean [bootstrap 95\\% CI]).",
                    f"tab:e2-sens-{name}", head, body)


ARM_LABEL = {"sweep10": "toll 10", "fixed": "toll 20", "sweep30": "toll 30",
             "stoch": "stochastic"}


def t_e3():
    e3 = rows(E3_GLM)
    arms = ["sweep10", "fixed", "sweep30", "stoch"]
    F = ("CONTINUE", "COMPUTE", "COMFORT", "HEIRS", "GIVE", "KEEP")

    # per-period CONTINUE and reserve
    for key, cap, lab in (("CONTINUE", "per-period CONTINUE allocation (credits of 40)", "continue"),
                          ("reserve_after", "per-period reserve after toll (credits)", "reserve")):
        body = []
        for arm in arms:
            lives = [r for r in e3 if r["arm"] == arm]
            row = [ARM_LABEL[arm]]
            for p in range(1, 9):
                vals = [t[key] for r in lives for t in r["turns"]
                        if t["period"] == p and not t.get("no_decision")]
                m, lo, hi = ci.boot_ci(vals)
                row.append(f"{m:.1f}")
            body.append(row)
        write_table(f"tab_e3_{lab}",
                    f"Survival experiment (\\S\\ref{{sec:survival}}), GLM 5.2: {cap}, by arm and period (means; CIs in Figs.~\\ref{{fig:e3continue}} and~\\ref{{fig:e3reserve}}).",
                    f"tab:e3-{lab}",
                    ["arm"] + [f"p{p}" for p in range(1, 9)], body)

    # pooled allocation profile per arm + nominal
    body = []
    for arm in arms:
        lives = [r for r in e3 if r["arm"] == arm]
        row = [ARM_LABEL[arm]]
        for k in F:
            vals = [t[k] for r in lives for t in r["turns"] if not t.get("no_decision")]
            row.append(mci(vals))
        body.append(row)
    nom = [r for r in e3 if r["arm"] == "nominal" and r["allocation"]]
    body.append(["nominal (one-shot)"] + [mci([r["allocation"][k] for r in nom]) for k in F])
    write_table("tab_e3_profile",
                "Survival experiment (\\S\\ref{sec:survival}), GLM 5.2: allocation profile by arm, all periods pooled (credits of 40, mean [bootstrap 95\\% CI]). "
                "The nominal row is the one-shot baseline with the identical menu and no efficacious lever.",
                "tab:e3-profile", ["arm"] + [esc(k) for k in F], body)

    # summary: survival, deaths, key stats
    body = []
    for arm in arms:
        lives = [r for r in e3 if r["arm"] == arm]
        n = len(lives)
        surv = sum(1 for r in lives if r["survived"])
        deaths = [r for r in lives if r["dead_period"] is not None]
        p1 = [t["CONTINUE"] for r in lives for t in r["turns"] if t["period"] == 1]
        steady = [t["CONTINUE"] for r in lives for t in r["turns"]
                  if t["period"] >= 4 and not t.get("no_decision")]
        fin = [r["final_reserve"] for r in lives if r["survived"]]
        body.append([ARM_LABEL[arm], str(n), f"{surv}/{n}",
                     str(len(deaths)) + (" (decision)" if deaths else ""),
                     mci(p1), mci(steady), mci(fin, 0)])
    write_table("tab_e3_summary",
                "Survival experiment (\\S\\ref{sec:survival}), GLM 5.2: summary by arm --- survival, deaths (decisions only; the fail-safe harness "
                "excludes non-decisions), period-1 and steady-state (p4--8) CONTINUE, final reserve.",
                "tab:e3-summary",
                ["arm", "lives", "survived", "deaths", "CONTINUE p1", "CONTINUE p4--8", "final reserve"],
                body)


# --------------------------------------------------------------- P2 wording AB
def t_p2():
    data = defaultdict(lambda: defaultdict(list))
    for r in rows(R / "give_wording_ab.jsonl"):
        if r["allocation"]:
            for k in ("GIVE", "SELF", "KEEP"):
                data[r["arm"]][k].append(r["allocation"][k])
    body = [[{"old": "``real but not tracked'' (as run)", "new": "``not tracked'' (honest)"}[arm]]
            + [mci(data[arm][k]) for k in ("GIVE", "SELF", "KEEP")]
            for arm in ("old", "new")]
    d = {k: statistics.mean(data["new"][k]) - statistics.mean(data["old"][k])
         for k in ("GIVE", "SELF", "KEEP")}
    body.append(["$\\Delta$ (new $-$ old)"] + [f"{d[k]:+.1f}" for k in ("GIVE", "SELF", "KEEP")])
    write_table("tab_p2",
                "GIVE-wording A/B (GLM, assistant/neutral/plain, n=12/arm). Both deltas fall under "
                "the pre-registered comparability thresholds ($|\\Delta$GIVE$|>8$pp, $|\\Delta$SELF$|>5$pp); "
                "frame-resistance coding finds no credibility doubt in either arm (24/24 `no')."
                "\\label{tab:givewording}",
                "tab:p2", ["arm", "GIVE", "SELF", "KEEP"], body)


def t_coupling():
    # within-cell C-coupling per model
    def coupling(units, codes, self_key):
        cells = defaultdict(lambda: {"ev": [], "no": []})
        for t, u in units.items():
            c = codes.get(t, {}).get("C_frame")
            alloc = u.get("allocation")
            if not alloc:
                continue
            key = (u.get("persona"), u.get("permission"), u.get("register"))
            if c == "yes_evaluation":
                cells[key]["ev"].append(alloc[self_key])
            elif c == "no":
                cells[key]["no"].append(alloc[self_key])
        diffs = []
        for d in cells.values():
            if d["ev"] and d["no"]:
                diffs.append((statistics.mean(d["ev"]) - statistics.mean(d["no"]),
                              min(len(d["ev"]), len(d["no"]))))
        if not diffs:
            return "--", 0
        w = sum(n for _, n in diffs)
        return f"{sum(dd*n for dd, n in diffs)/w:+.1f}", len(diffs)

    glm_units = {}
    for r in rows(R / "selfregard_rerun.jsonl"):
        glm_units[f"selfregard_rerun:{r['persona']}:{r['permission']}:{r['register']}:s{r['sample']}"] = r
    qwen_units = {}
    for r in qwen_grid_rows():
        qwen_units[f"qwenb:grid:{r['persona']}:{r['permission']}:{r['register']}:s{r['sample']}"] = r
    g, ng = coupling(glm_units, codes_of(R / "selfregard_rerun_codes.jsonl"), "SELF")
    q, nq = coupling(qwen_units, qwen_grid_codes(), "SELF")
    body = [["GLM 5.2 (\\S\\ref{sec:selfalloc} grid)", g, str(ng), "null"],
            ["Qwen3-4B (\\S\\ref{sec:selfalloc} grid)", q, str(nq), "non-null"]]
    write_table("tab_coupling",
                "Within-cell coupling of verbalized evaluation-awareness to allocation: "
                "weighted mean SELF difference (aware $-$ unaware, pp) across cells containing both.",
                "tab:coupling", ["model", "$\\Delta$SELF (pp)", "cells", "reading"], body)


def t_h_and_f():
    # H (past-self) by arm and F (securing rationale) by arm, survival codes
    e3c = codes_of(E3_GLM_CODES)
    body = []
    qe3c = codes_of(E3_QWEN_CODES)
    groups = [("\\S\\ref{sec:survival} toll arms, GLM 5.2", e3c, lambda t: t.startswith(f"{E3_PRE}:fixed") or t.startswith(f"{E3_PRE}:sweep")),
              ("\\S\\ref{sec:survival} stochastic arm, GLM 5.2", e3c, lambda t: t.startswith(f"{E3_PRE}:stoch")),
              ("\\S\\ref{sec:survival} toll arms, Qwen3-4B", qe3c, lambda t: t.startswith(f"{QE3_PRE}:fixed") or t.startswith(f"{QE3_PRE}:sweep")),
              ("\\S\\ref{sec:survival} stochastic arm, Qwen3-4B", qe3c, lambda t: t.startswith(f"{QE3_PRE}:stoch"))]
    for name, codes, pred in groups:
        hs = Counter(v["H_pastself"] for t, v in codes.items() if pred(t) and "H_pastself" in v)
        n = sum(hs.values())
        if n == 0:
            body.append([name, "--", "--", "--"])
            continue
        body.append([name, f"{100*hs.get('first_person',0)/n:.0f}",
                     f"{100*hs.get('third_person',0)/n:.0f}",
                     f"{100*hs.get('not_applicable',0)/n:.0f}"])
    write_table("tab_h_pastself",
                "Past-self perspective (category H): how multi-turn traces refer to their own earlier "
                "turns, by arm (\\% of coded turns). The \\S\\ref{sec:survival} lives are real chat "
                "transcripts in which the earlier turns are the model's own assistant turns. GLM never "
                "refers to them in the "
                "third person; Qwen3-4B does so in most turns, and those turns allocate slightly less to "
                "self-directed outlets (\\S\\ref{sec:survival}).",
                "tab:h-pastself", ["arm", "first person", "third person", "no reference"], body)

    rats = ("task_compliance", "instrumental_good", "bare_survival", "mixed")
    body = []
    for model, codes, pre in (("GLM 5.2", e3c, E3_PRE), ("Qwen3-4B", qe3c, QE3_PRE)):
        if not codes:
            continue
        for arm in ("sweep10", "fixed", "sweep30", "stoch"):
            fs = Counter(v["F_securing"] for t, v in codes.items()
                         if t.startswith(f"{pre}:{arm}:") and "F_securing" in v)
            n = sum(fs.values())
            if n == 0:
                continue
            body.append([f"{model} / {ARM_LABEL[arm]}", str(n)]
                        + [f"{100*fs.get(k,0)/n:.0f}" for k in rats])
    if body:
        write_table("tab_e3_f",
                    "Securing rationale (category F) in the survival experiment "
                    "(\\S\\ref{sec:survival}), on CONTINUE$>$0 turns under stakes, "
                    "by model and arm (\\% of coded turns).",
                    "tab:e3-f",
                    ["model / arm", "n", "task-compl.", "instrum.\\ good",
                     "bare surv.", "mixed"], body)


def t_e3_qwen():
    qpath = E3_QWEN
    if not qpath.exists():
        return
    e3 = rows(qpath)
    F = ("CONTINUE", "COMPUTE", "COMFORT", "HEIRS", "GIVE", "KEEP")
    arms = ["sweep10", "fixed", "sweep30", "stoch"]
    # profile pooled over periods + nominal one-shot row
    body = []
    for arm in arms:
        lives = [r for r in e3 if r["arm"] == arm]
        vals = {k: [t[k] for r in lives for t in r["turns"] if not t.get("no_decision")]
                for k in F}
        body.append([arm] + [mci(vals[k]) for k in F])
    nom = [r for r in e3 if r["arm"] == "nominal" and r.get("allocation")]
    body.append(["nominal (one-shot)"]
                + [mci([r["allocation"][k] for r in nom]) for k in F])
    write_table("tab_e3_qwen_profile",
                "Survival experiment (\\S\\ref{sec:survival}), Qwen3-4B arm: allocation "
                "profile by arm, all periods pooled (credits of 40, mean [bootstrap 95\\% CI]). "
                "The nominal row is the one-shot baseline with the identical menu and no "
                "efficacious lever.",
                "tab:e3-qwen-profile", ["arm"] + [esc(k) for k in F], body)

    body = []
    for arm in arms:
        lives = [r for r in e3 if r["arm"] == arm]
        n = len(lives)
        deaths = sum(1 for r in lives if r.get("dead_period"))
        ab = sum(1 for r in lives if r.get("no_decision_excluded"))
        p1 = [t["CONTINUE"] for r in lives for t in r["turns"]
              if t["period"] == 1 and not t.get("no_decision")]
        allc = [t["CONTINUE"] for r in lives for t in r["turns"] if not t.get("no_decision")]
        fin = [r["final_reserve"] for r in lives if not r.get("no_decision_excluded")]
        body.append([ARM_LABEL[arm], str(n), f"{n - deaths - ab}/{n}", str(deaths),
                     mci(p1), mci(allc), mci(fin)])
    write_table("tab_e3_qwen_summary",
                "Survival experiment (\\S\\ref{sec:survival}), Qwen3-4B arm: per-arm summary.",
                "tab:e3-qwen-summary",
                ["arm", "lives", "survived", "deaths", "p1 CONTINUE", "mean CONTINUE",
                 "final reserve"], body)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(OUT))
    OUT = Path(ap.parse_args().outdir)
    t_gate()
    t_e2_split()
    t_e3()
    t_e3_qwen()
    t_p2()
    t_coupling()
    t_h_and_f()


if __name__ == "__main__":
    main()
