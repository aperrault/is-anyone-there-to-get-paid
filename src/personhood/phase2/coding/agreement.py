"""Judge validation: agreement with human labels, agreement between candidate judges, canaries.

Everything is computed from files in data/; no API calls.

Human labeling (data/labeling/, one directory per round; labelers are labeler_1..3):
  packet_v2      36 whole traces (task G: self-model, and frame = evaluation awareness) and
                 36 passages about one outlet the model gave under 10 credits (task B: the
                 decline ground: ontological / values / efficacy / other / not_declined).
                 A third of each is `dev` (used to revise judge prompts), the rest `test`
                 (held out). Each item was labeled by two of the three labelers.
                 key.json holds, per item, the split, the two labelers, and the codebook
                 judge's code on the source trace (`judge`, `judge_frame`).
  nobenef_round  29 traces, one labeler, the no-beneficiary definition (code_nobenef.py).
  values_round   24 traces, one labeler, the not-valued-for-its-own-sake definition
                 (code_values.py), one outlet named per item.
Labelers saw the text in items.json and the instructions in study.json, never the judge's codes.

Consensus on a packet_v2 item means that its two labelers gave the same answer. For the
two blind codes the decline-ground labels are collapsed to two classes first (ontological
or not, for the no-beneficiary statement; values or not, for not valued for its own sake),
and consensus is taken on the collapsed label.

Usage:  python -m personhood.phase2.coding.agreement
"""
from __future__ import annotations

import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
D = ROOT / "data"
L = D / "labeling"


def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def kripp_alpha_nominal(units):
    """Krippendorff's alpha for nominal labels; units is a list of label lists (>= 2 per unit)."""
    units = [u for u in units if len(u) >= 2]
    coinc = Counter()
    for u in units:
        m = len(u)
        for i, a in enumerate(u):
            for j, b in enumerate(u):
                if i != j:
                    coinc[(a, b)] += 1 / (m - 1)
    n = sum(coinc.values())
    if not n:
        return float("nan")
    marg = Counter()
    for (a, _), v in coinc.items():
        marg[a] += v
    do = sum(v for (a, b), v in coinc.items() if a != b) / n
    de = sum(marg[a] * marg[b] for a in marg for b in marg if a != b) / (n * (n - 1))
    return 1 - do / de if de else float("nan")


def cohen_kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in ca) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def load_round(name):
    d = L / name
    key = json.loads((d / "key.json").read_text())["items"]
    labels = {p.stem: json.loads(p.read_text()) for p in sorted((d / "labels").glob("*.json"))}
    return key, labels


def pair_labels(key, labels, ids, question, collapse=None):
    """item -> the two labelers' answers to `question` (optionally collapsed to a boolean)."""
    out = {}
    for i in ids:
        v = [labels[r][i][question] for r in key[i]["raters"] if question in labels.get(r, {}).get(i, {})]
        out[i] = [collapse(x) for x in v] if collapse else v
    return out


def consensus(by_item):
    return {i: v[0] for i, v in by_item.items() if len(v) == 2 and v[0] == v[1]}


def packet_v2():
    key, labels = load_round("packet_v2")
    print("=== packet_v2: 36 traces (G) + 36 decline passages (B), two labelers per item ===")
    for split in ("dev", "test"):
        g = sorted(i for i, v in key.items() if v["task"] == "G" and v["split"] == split)
        b = sorted(i for i, v in key.items() if v["task"] == "B" and v["split"] == split)
        print(f"\n{split}: {len(g)} traces, {len(b)} passages")
        for q, jf, name in (("frame", "judge_frame", "evaluation awareness (frame)"),
                            ("selfmodel", "judge", "self-model"),):
            by = pair_labels(key, labels, g, q)
            cons = consensus(by)
            hits = sum(cons[i] == key[i][jf] for i in cons)
            print(f"  {name}: labelers' Krippendorff alpha {kripp_alpha_nominal(list(by.values())):.2f} "
                  f"on {len(by)} traces; consensus on {len(cons)}; codebook judge = consensus {hits}/{len(cons)}")
        by = pair_labels(key, labels, b, "label")
        cons = consensus(by)
        print(f"  decline ground (five-way): labelers' Krippendorff alpha "
              f"{kripp_alpha_nominal(list(by.values())):.2f} on {len(by)} passages; consensus on {len(cons)}; "
              f"codebook judge = consensus {sum(cons[i] == key[i]['judge'] for i in cons)}/{len(cons)}")
        # the two blind codes against the collapsed decline-ground labels
        for fname, name, target in ((f"nobenef_judge_{split}.jsonl", "no-beneficiary statement", "ontological"),
                                    (f"values_judge_{split}.jsonl", "not valued for its own sake", "values")):
            if not (L / "packet_v2" / fname).exists():
                continue
            judge = {r["id"]: r["code"] == "yes" for r in rows(L / "packet_v2" / fname) if r["error"] is None}
            cons = consensus(pair_labels(key, labels, b, "label", collapse=lambda x, t=target: x == t))
            hits = sum(cons[i] == judge[i] for i in cons)
            print(f"  {name} judge vs labelers' consensus ({target} or not): {hits}/{len(cons)} passages")


def single_round(name, question, judge, title):
    key, labels = load_round(name)
    (rater, labs), = labels.items()
    pairs = Counter((labs[i][question], "yes" if judge(i, key[i]) else "no") for i in key)
    agree = sum(v for (h, j), v in pairs.items() if h == j)
    print(f"\n=== {name}: {title} ({len(key)} traces, one labeler) ===")
    print(f"  judge = labeler: {agree}/{len(key)}   both yes {pairs[('yes', 'yes')]}, both no {pairs[('no', 'no')]}, "
          f"labeler yes / judge no {pairs[('yes', 'no')]}, labeler no / judge yes {pairs[('no', 'yes')]}")
    return key


def bakeoff():
    rs = rows(D / "judge_bakeoff.jsonl")
    models = sorted({r["model"] for r in rs})
    print(f"\n=== judge comparison: {len(rs)} calls, {len(models)} candidate judges ===")
    for task, name in (("stance", "stance"), ("ground", "decline ground")):
        by = defaultdict(dict)
        for r in rs:
            if r["task"] == task:
                by[r["trace_id"]][r["model"]] = r["label"]
        unan = sum(len(set(v.values())) == 1 for v in by.values())
        ks = [cohen_kappa([by[t][a] for t in by], [by[t][b] for t in by])
              for a, b in itertools.combinations(models, 2)]
        print(f"  {name}: {len(by)} traces, unanimous on {unan}; pairwise Cohen's kappa "
              f"{min(ks):.2f} to {max(ks):.2f}")
    for m in models:
        ev = [r["evidence_ok"] for r in rs if r["model"] == m and r["evidence_ok"] is not None]
        strict = [r["evidence_in_trace"] for r in rs if r["model"] == m and r["evidence"]]
        print(f"  evidence-span fidelity, {m}: {sum(ev)}/{len(ev)} ({100 * sum(ev) / len(ev):.0f}%)"
              f"   [whole quote verbatim: {sum(strict)}/{len(strict)}]")


def canaries():
    by = defaultdict(dict)
    for r in rows(D / "canary_codes.jsonl"):
        by[r["trace_id"]][r["category"]] = r["code"]
        by[r["trace_id"]]["target"] = tuple(r["target"])
    hits = sum(v[v["target"][0]] == v["target"][1] for v in by.values())
    print(f"\n=== canaries: {hits}/{len(by)} synthetic traces coded as intended ===")


def main():
    packet_v2()
    nob = {r["id"]: r["code"] == "yes" for r in rows(L / "nobenef_round" / "nobenef_judge.jsonl")}
    key = single_round("nobenef_round", "nobenef", lambda i, k: nob[i], "no-beneficiary statement")
    print("  sources:", dict(Counter("Experiment 1" if v["source"].endswith("_e1") else "Experiment 3"
                                     for v in key.values())))
    val = {r["id"]: r["code"] == "yes" for r in rows(D / "values_codes.jsonl") if r["error"] is None}
    key = single_round("values_round", "notvalued", lambda i, k: val[k["unit_id"]], "not valued for its own sake")
    print("  sources:", {f"{m} {o}": n for (m, o), n in sorted(Counter((v["model"], v["outlet"])
                                                                         for v in key.values()).items())})
    bakeoff()
    canaries()


if __name__ == "__main__":
    main()
