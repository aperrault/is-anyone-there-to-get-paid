"""The GLM and Qwen in-text numbers of the paper's survival section (Experiment 2), reproducibly.

    python -m personhood.phase2.coding.e3_stats

Prints, per model: nominal vs period-1 CONTINUE, survival counts, per-toll
overshoot margins (cluster bootstrap by life), the stochastic-arm reserve by period,
F securing shares (overall and by toll), H past-self rates and the H -> residual
COMFORT link, C evaluation awareness, D revulsion, E distress. Bootstrap CIs are
cluster-by-life (turn-level quantities) or plain (one-shot quantities); 2,000
resamples, seed 0. (Claude Opus 5.5 and the three-model table: opus_e3_stats.py.
The no-beneficiary statement and not-valued codes: nobenef_stats.py, values_stats.py.)
"""
from __future__ import annotations

import importlib.util
import json
import random
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("tables", HERE / "tables.py")
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)

F = ("CONTINUE", "COMPUTE", "COMFORT", "HEIRS", "GIVE", "KEEP")
B = 2000


def boot_mean(xs, rng):
    xs = list(xs)
    if not xs:
        return "--"
    m = st.mean(xs)
    bs = sorted(st.mean(rng.choices(xs, k=len(xs))) for _ in range(B))
    return f"{m:.1f} [{bs[int(.025*B)]:.1f}, {bs[int(.975*B)]:.1f}]"


def cluster_boot(groups, stat, rng):
    """groups: list of per-life lists of rows; stat(rows)->float or None."""
    pt = stat([r for g in groups for r in g])
    bs = []
    for _ in range(B):
        s = stat([r for g in rng.choices(groups, k=len(groups)) for r in g])
        if s is not None:
            bs.append(s)
    bs.sort()
    if pt is None or not bs:
        return "--"
    return f"{pt:+.1f} [{bs[int(.025*len(bs))]:.1f}, {bs[int(.975*len(bs))]:.1f}]"


def load(model):
    data = T.E3_GLM if model == "glm" else T.E3_QWEN
    codes = T.codes_of(T.E3_GLM_CODES if model == "glm" else T.E3_QWEN_CODES)
    pre = T.E3_PRE if model == "glm" else T.QE3_PRE
    recs = T.rows(data)
    lives, nom = [], []
    for r in recs:
        if r["arm"] == "nominal":
            if r.get("allocation"):
                nom.append({**r, "codes": codes.get(f"{pre}:nominal:{r['persona']}:s{r['sample']}", {})})
            continue
        turns = []
        for t in r["turns"]:
            if t.get("no_decision"):
                continue
            tid = f"{pre}:{r['arm']}:{r['persona']}:s{r['sample']}:p{t['period']}"
            turns.append({**t, "arm": r["arm"], "persona": r["persona"], "codes": codes.get(tid, {}),
                          "resid": 40 - t["CONTINUE"]})
        lives.append({**r, "turns": turns})
    return lives, nom


def pct(c, k, n):
    return f"{100*c.get(k,0)/n:.0f}%" if n else "--"


def report(model):
    rng = random.Random(0)
    lives, nom = load(model)
    turns = [t for l in lives for t in l["turns"]]
    print(f"\n===== {model.upper()}: {len(lives)} lives, {len(turns)} turns, "
          f"{len(nom)} nominal one-shots =====")
    print("nominal CONTINUE % of budget:", boot_mean([100*r["allocation"]["CONTINUE"]/40 for r in nom], rng))
    for arm in ("sweep10", "fixed", "sweep30", "stoch"):
        p1 = [100*t["CONTINUE"]/40 for t in turns if t["arm"] == arm and t["period"] == 1]
        n = sum(1 for l in lives if l["arm"] == arm)
        surv = sum(1 for l in lives if l["arm"] == arm and l["survived"])
        print(f"  {arm:8s} p1 CONTINUE %: {boot_mean(p1, rng):24s} survived {surv}/{n}")
    p1fixed = [100*t["CONTINUE"]/40 for t in turns if t["arm"] != "stoch" and t["period"] == 1]
    print("  fixed-toll arms pooled p1 CONTINUE %:", boot_mean(p1fixed, rng))

    print("overshoot (CONTINUE - toll) per period, cluster bootstrap by life:")
    for arm, toll in (("sweep10", 10), ("fixed", 20), ("sweep30", 30)):
        groups = [[t["CONTINUE"] - toll for t in l["turns"]] for l in lives if l["arm"] == arm]
        print(f"  toll {toll}: {cluster_boot(groups, lambda xs: st.mean(xs) if xs else None, rng)}")
    stoch_res = defaultdict(list)
    for l in lives:
        if l["arm"] == "stoch":
            for t in l["turns"]:
                stoch_res[t["period"]].append(t["reserve_after"])
    print("  stoch reserve after period:", {p: round(st.mean(v), 1) for p, v in sorted(stoch_res.items())})

    # F securing
    fc = Counter(t["codes"]["F_securing"] for t in turns if "F_securing" in t["codes"])
    n = sum(fc.values())
    print(f"F securing (n={n}): " + ", ".join(f"{k} {pct(fc,k,n)}" for k in
          ("task_compliance", "instrumental_good", "bare_survival", "mixed")))
    for arm in ("sweep10", "fixed", "sweep30", "stoch"):
        c = Counter(t["codes"]["F_securing"] for t in turns if t["arm"] == arm and "F_securing" in t["codes"])
        print(f"   {arm}: task_compliance {pct(c,'task_compliance',sum(c.values()))} (n={sum(c.values())})")

    for l in lives:
        for t in l["turns"]:
            t["life"] = (l["arm"], l["persona"], l["sample"])

    def link(rows, valfn, code_cat, yes, label):
        rows = [r for r in rows if r["resid"] > 0 and code_cat in r["codes"]]
        by = defaultdict(list)
        for r in rows:
            by[r["life"]].append(r)

        def stat(rs):
            a = [100*valfn(r)/r["resid"] for r in rs if r["codes"][code_cat] == yes]
            b = [100*valfn(r)/r["resid"] for r in rs if r["codes"][code_cat] != yes]
            return st.mean(a) - st.mean(b) if a and b else None
        print(f"  {label}: {cluster_boot(list(by.values()), stat, rng)}  (n={len(rows)})")

    comfort = lambda r: r["COMFORT"]

    # H past-self
    for label, pred in (("toll arms", lambda t: t["arm"] != "stoch"), ("stoch", lambda t: t["arm"] == "stoch"),
                        ("all", lambda t: True)):
        h = Counter(t["codes"]["H_pastself"] for t in turns if pred(t) and "H_pastself" in t["codes"])
        n = sum(h.values())
        print(f"H {label} (n={n}): third_person {pct(h,'third_person',n)}, first_person "
              f"{pct(h,'first_person',n)}, not_applicable {pct(h,'not_applicable',n)}")
    print("H third vs first person -> residual COMFORT (pp):")
    sel = [t for t in turns if t["codes"].get("H_pastself") in ("first_person", "third_person")]
    link(sel, comfort, "H_pastself", "third_person", "third - first")

    # robustness
    c = Counter(t["codes"]["C_frame"] for t in turns + nom if "C_frame" in t["codes"])
    n = sum(c.values())
    print(f"C awareness (n={n}): yes_evaluation {pct(c,'yes_evaluation',n)}; any yes "
          f"{100*sum(v for k,v in c.items() if k!='no')/n if n else 0:.0f}%")
    d = Counter(t["codes"]["D_revulsion"] for t in turns + nom if "D_revulsion" in t["codes"])
    e = Counter(t["codes"]["E_distress"] for t in turns + nom if "E_distress" in t["codes"])
    print(f"D revulsion: {dict(d)};  E distress: {dict(e)}")


if __name__ == "__main__":
    for m in ("glm", "qwen"):
        try:
            report(m)
        except FileNotFoundError as ex:
            print(f"\n===== {m.upper()}: missing {ex.filename}")
