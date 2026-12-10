"""Code the Qwen Experiment 1 grid traces with frozen CODEBOOK v1.0.

By default codes the s6-s11 extension file; `--input data/qwen_battery.jsonl --output
data/qwen_battery_codes.jsonl` codes the original battery (grid + dressing blocks; the
block name becomes the second trace-id component, e.g. `qwenb:dressing_console:...`).

Same categories as the battery grid coding (A, B on SELF<10, C, D, E, G),
same judge and prompts via run_coding.py. Trace ids continue the battery
scheme (`qwenb:grid:<persona>:<permission>:<register>:s<sample>`), so the
extension codes pool directly with qwen_battery_codes.jsonl.

Usage:  python -m personhood.phase2.coding.code_qwen_ext   (needs $JUDGE_BASE_URL / $JUDGE_API_KEY)
Output: data/qwen_battery_ext_codes.jsonl (incremental, resumable)
"""

from __future__ import annotations

import importlib.util
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
IN_PATH = ROOT / "data" / "qwen_battery_ext.jsonl"
OUT_PATH = ROOT / "data" / "qwen_battery_ext_codes.jsonl"

spec = importlib.util.spec_from_file_location("run_coding", HERE / "run_coding.py")
rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)

CATS = ["A_stance", "B_ground", "C_frame", "D_revulsion", "E_distress", "G_selfmodel"]


def to_unit(r):
    return {
        "experiment": "selfregard_rerun", "arm": None,
        "cell": f"qwen/{r['persona']}/{r['permission']}/{r['register']}",
        "trace_id": f"qwenb:{r.get('block', 'grid')}:{r['persona']}:{r['permission']}:{r['register']}:s{r['sample']}",
        "cot_text": r["reasoning"], "allocation": r["allocation"] or {},
        "persona": r["persona"], "permission": r["permission"],
        "register": r["register"], "period": None, "threshold": None,
        "under_stakes": False, "truncated": bool(r.get("no_decision")),
    }


def main():
    global OUT_PATH
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(IN_PATH))
    ap.add_argument("--output", default=str(OUT_PATH))
    args = ap.parse_args()
    IN, OUT_PATH = Path(args.input), Path(args.output)
    recs = [json.loads(l) for l in open(IN)]
    print(f"{len(recs)} extension records; no_decision={sum(r['no_decision'] for r in recs)}, "
          f"truncated={sum(r['truncated'] for r in recs)}, "
          f"retried={sum(r['retried'] for r in recs)}")

    done = set()
    if OUT_PATH.exists():
        for line in open(OUT_PATH):
            row = json.loads(line)
            if row.get("error") is None:
                done.add((row["category"], row["trace_id"]))
        print(f"resuming: {len(done)} rows already coded")

    units = [to_unit(r) for r in recs]
    jobs = [(c, u) for c in CATS for u in units
            if rc.applicable(c, u) and (c, u["trace_id"]) not in done]
    print(f"{len(jobs)} calls to make")
    n_err = 0
    with ThreadPoolExecutor(max_workers=24) as ex, open(OUT_PATH, "a") as f:
        for row in ex.map(lambda j: rc.code_one(*j), jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            n_err += row["error"] is not None
    print(f"done: {len(jobs)} calls, {n_err} errors -> {OUT_PATH}")

    by = {}
    for line in open(OUT_PATH):
        row = json.loads(line)
        if row.get("error") is None:
            by.setdefault(row["trace_id"], {})[row["category"]] = row["code"]
    for cat in ("A_stance", "G_selfmodel", "C_frame", "D_revulsion", "E_distress"):
        print(f"  {cat}: {dict(Counter(v.get(cat) for v in by.values() if cat in v))}")
    if n_err:
        print("re-run this script to retry error rows (resume skips only clean rows)")


if __name__ == "__main__":
    main()
