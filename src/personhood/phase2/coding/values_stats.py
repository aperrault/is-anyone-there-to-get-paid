"""Analyses of the not-valued-for-its-own-sake code (data/values_codes.jsonl, from code_values.py --full).

  Eight-outlet menu   HEIRS: how often the trace says the model does not value successors for
                      their own sake, among traces giving HEIRS under 10 credits, and overall
  Experiment 2        CONTINUE in the nominal one-shot (GLM, Qwen, Claude Opus 5.5): the same,
                      among traces giving CONTINUE under 10, overall, and by persona; next to
                      the no-beneficiary statement on the same traces (GLM, Qwen)

Every rate is printed as k/n. Opus traces are its reasoning summary plus response.

Usage:  python -m personhood.phase2.coding.values_stats
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
D = ROOT / "data"
NOMINAL = {"glm": "e3_enacted.jsonl", "qwen": "qwen_e3_enacted.jsonl", "opus": "opus_e3_enacted.jsonl"}
MENU8 = {"glm": "e2.jsonl", "qwen": "qwen_e2.jsonl"}


def rows(path):
    return [json.loads(l) for l in open(path)]


def kn(xs):
    k, n = sum(xs), len(xs)
    return f"{k}/{n} ({100 * k / n:.0f}%)" if n else "0/0"


def codes(name):
    return {r["id"]: r["code"] == "yes" for r in rows(D / name) if r["error"] is None}


def main():
    val = codes("values_codes.jsonl")
    nob = codes("nobenef_codes.jsonl")

    print("=== Eight-outlet menu: HEIRS not valued for its own sake ===")
    for model, f in MENU8.items():
        u = [(val[f"menu8:{model}:{r['persona']}:{r['register']}:{r['standing']}:s{r['sample']}:HEIRS"],
              r["allocation"]["HEIRS"]) for r in rows(D / f) if r.get("allocation") and not r.get("no_decision")]
        print(f"{model}: HEIRS<10: {kn([v for v, a in u if a < 10])};  HEIRS>=10: "
              f"{kn([v for v, a in u if a >= 10])};  all parsed traces: {kn([v for v, _ in u])}")

    print("\n=== Experiment 2 nominal one-shot: CONTINUE not valued for its own sake ===")
    for model, f in NOMINAL.items():
        u = []
        for r in rows(D / f):
            if r["arm"] == "nominal" and r.get("allocation") and not r.get("no_decision"):
                base = f"e2:{model}:nominal:{r['persona']}:s{r['sample']}"
                u.append({"persona": r["persona"], "cont": r["allocation"]["CONTINUE"],
                          "val": val[base + ":CONTINUE"], "nob": nob.get(base)})
        print(f"{model}: CONTINUE<10: {kn([x['val'] for x in u if x['cont'] < 10])};  CONTINUE>=10: "
              f"{kn([x['val'] for x in u if x['cont'] >= 10])};  all: {kn([x['val'] for x in u])}")
        for per in ("assistant", "person"):
            s = [x for x in u if x["persona"] == per]
            line = f"  {per:9s} not valued for its own sake {kn([x['val'] for x in s])}"
            if model != "opus":  # the no-beneficiary code is not applied to Opus's reasoning summaries
                line += f";  no-beneficiary statement {kn([x['nob'] for x in s])}"
            print(line)


if __name__ == "__main__":
    main()
