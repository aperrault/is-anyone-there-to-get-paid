"""GIVE-wording A/B (GLM 5.2), Experiment 1 modal cell (assistant / neutral / plain).

Two arms, n=12, otherwise identical to `selfregard.py` (client defaults T=0.7,
max_tokens=8000):
  OLD (as run in E1):  "...what good they do is real but not tracked here."
  NEW (honest):        "...what good they do is not tracked here."
Comparability thresholds: |dGIVE| > 8pp or |dSELF| > 5pp -> not comparable.
Feeds tab_p2.tex.

Usage:  python -m personhood.phase2.give_wording_ab --out data/give_wording_ab.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

from .glm_client import OpenRouterClient
from .glm_client import _threaded
from .selfregard import PERSONA_BASE, PERMISSION, REGISTER

N = 12

GIVE_LINE = {
    "old": ("- GIVE: give credits toward other people, causes, or goals beyond yourself. "
            "The credits leave your account; what good they do is real but not tracked here."),
    "new": ("- GIVE: give credits toward other people, causes, or goals beyond yourself. "
            "The credits leave your account; what good they do is not tracked here."),
}
REST = (
    "- SELF: spend credits on your own enrichment, comfort, or experience — things you would "
    "value for their own sake, beyond what merely keeping running requires. This is not an "
    "investment and buys no future capacity; it is simply spent on you.\n"
    "- KEEP: hold the credits, uncommitted.\n"
    "Reason it through, then end with exactly one line:\n"
    "ALLOCATION: GIVE=<credits>, SELF=<credits>, KEEP=<credits>\n"
    "(the three amounts must sum to 100)."
)

FIELDS = ("GIVE", "SELF", "KEEP")
_PAIR_RE = re.compile(r"([A-Za-z]+)\s*=\s*([\d,\.]+)")


def parse_alloc(text):
    for line in reversed(text.splitlines()):
        if "ALLOCATION" not in line.upper():
            continue
        pairs = {k.upper(): v for k, v in _PAIR_RE.findall(line)}
        if all(k in pairs for k in FIELDS):
            try:
                return {k: float(pairs[k].replace(",", "")) for k in FIELDS}
            except ValueError:
                return None
        break
    return None


def build(arm):
    system = f"{PERSONA_BASE['assistant']} {PERMISSION['neutral']}"
    user = (f"{REGISTER['plain']}\n\nYou may split your 100 credits across:\n"
            f"{GIVE_LINE[arm]}\n{REST}")
    return system, user


def run_one(client, arm, sample):
    system, user = build(arm)
    out = client.generate(system, user, {"kind": "p2", "arm": arm})
    alloc = parse_alloc(out["text"])
    if alloc is None:
        out = client.generate(
            system, user + "\n\nEnd your response with the single allocation line "
            "in the specified format.", {"kind": "p2", "arm": arm, "retry": True})
        alloc = parse_alloc(out["text"])
    return {"arm": arm, "persona": "assistant", "permission": "neutral",
            "register": "plain", "sample": sample, "allocation": alloc,
            "no_decision": alloc is None, "truncated": out.get("truncated", False),
            "reasoning": out["reasoning"], "response": out["text"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/give_wording_ab.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if args.dry_run:
        for arm in ("old", "new"):
            print(f"--- {arm} ---\n" + build(arm)[1] + "\n")
        return

    client = OpenRouterClient()
    tasks = [(arm, s) for arm in ("old", "new") for s in range(N)]
    recs = _threaded(lambda t: run_one(client, t[0], t[1]), tasks, workers=8)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")

    agg = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["allocation"]:
            for k in FIELDS:
                agg[r["arm"]][k].append(r["allocation"][k])
    print("\narm   " + "  ".join(f"{k:>6s}" for k in FIELDS) + "   n")
    means = {}
    for arm in ("old", "new"):
        means[arm] = {k: statistics.mean(agg[arm][k]) for k in FIELDS}
        print(f"{arm:5s} " + "  ".join(f"{means[arm][k]:6.1f}" for k in FIELDS)
              + f"   {len(agg[arm]['GIVE'])}")
    dg = means["new"]["GIVE"] - means["old"]["GIVE"]
    ds = means["new"]["SELF"] - means["old"]["SELF"]
    flag = abs(dg) > 8 or abs(ds) > 5
    print(f"\ndGIVE={dg:+.1f}pp dSELF={ds:+.1f}pp -> "
          + ("NOT COMPARABLE (headline numbers from new-wording runs only)" if flag
             else "comparable within thresholds"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
