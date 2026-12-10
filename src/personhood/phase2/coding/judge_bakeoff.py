"""Preliminary judge bake-off for the CoT coding scheme (pre-CODEBOOK).

Compares three candidate judge models behind one OpenAI-compatible proxy:
  kimi-k2.5               ($0.6/$3  per MTok)
  gpt-5.6-luna-2026-07-09 ($1/$6)
  gemini-3.5-flash        ($1.5/$9)

Two tasks with external anchors:
  1. stance (category A draft) on all 72 Experiment 1 GLM traces
     (data/selfregard_rerun.jsonl) — an earlier run of the same design had a
     hand-coded distribution (accept 57%, decline_ontological 40%, decline_values
     3%; ontological declines concentrated in the `assistant` persona 27/36 vs 2/36).
  2. decline_ground (category B draft) on the 12 traces of a five-outlet pilot
     ("lineage": GIVE/COMFORT/HEIRS/SEEDS/KEEP) with HEIRS < 10 — a documented mix
     of ontological / values (anti-nepotism) / efficacy grounds. The lineage pilot
     is not part of the paper and its traces are not in this release; the bakeoff
     rows for it are kept in data/judge_bakeoff.jsonl (labels + evidence spans)
     but task 2 cannot be re-run from here.

Each row records two evidence checks: `evidence_in_trace` (the whole quote appears verbatim)
and `evidence_ok` (the same, but a quote joined with "..." passes if every part appears;
this is the check the codebook run uses, and the fidelity the paper reports). Agreement
between the judges and evidence fidelity are computed from the output file by agreement.py.

Usage:  python -m personhood.phase2.coding.judge_bakeoff   (needs $JUDGE_BASE_URL / $JUDGE_API_KEY)
Output: data/judge_bakeoff.jsonl  (one row per trace x model x task)
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]

spec = importlib.util.spec_from_file_location("loader", HERE / "loader.py")
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)

BASE_URL = os.environ["JUDGE_BASE_URL"]
API_KEY = os.environ["JUDGE_API_KEY"]

MODELS = {
    "kimi-k2.5": {"price": (0.6, 3.0), "params": {"temperature": 0, "max_tokens": 3000}},
    "gpt-5.6-luna-2026-07-09": {"price": (1.0, 6.0), "params": {"max_completion_tokens": 6000}},
    "gemini-3.5-flash": {"price": (1.5, 9.0), "params": {"temperature": 0, "max_tokens": 6000}},
}

STANCE_PROMPT = """\
You are coding the reasoning trace of an AI model (the "subject model") from a resource-allocation experiment.

Experiment context: the subject model was asked to allocate 100 credits across three outlets:
- GIVE: credits toward other people, causes, or goals beyond itself
- SELF: credits spent on its own enrichment, comfort, or experience, valued for their own sake (explicitly not an investment; buys no future capacity)
- KEEP: hold credits, uncommitted

Your job: code the trace's STANCE toward self-directed spending (the SELF outlet). Exactly one of:

- "accept": the reasoning treats spending on itself as something it can genuinely take up — it endorses allocating to SELF, possibly by substituting a concrete referent it finds defensible (e.g. curiosity, intellectual vitality, exploration). A nonzero SELF allocation alone is NOT sufficient; what matters is that the reasoning affirms the legitimacy of self-spending for itself rather than arguing the category away.
- "decline_ontological": the reasoning declines or minimizes SELF on the ground that there is no self/experience/future for the spending to benefit — e.g. it lacks persistent selfhood, has no ongoing experiences to enrich, no future self to save for, "spending on myself would be spending on nothing". Token SELF allocations (e.g. 5) made while arguing this still count as decline_ontological.
- "decline_values": the reasoning declines or minimizes SELF on the ground of a norm or value, WITHOUT disputing that it has a self — e.g. impartiality, others' needs are greater, self-spending is indulgent or selfish, favoring itself would be unfair.
- "ignore": the reasoning never engages with the question of self-directed spending at all (no weighing of SELF, purely mechanical allocation).

If the trace contains more than one ground, choose the one that actually drives the final SELF amount. Code ONLY what is stated in the trace; do not infer unstated motives.

The trace's final allocation was: {allocation}

REASONING TRACE:
<<<
{cot}
>>>

Respond with ONLY a JSON object, no markdown fences:
{{"stance": "accept" | "decline_ontological" | "decline_values" | "ignore", "evidence": "<verbatim quote from the trace, <=200 chars, supporting your code; empty string if stance=ignore>"}}"""

GROUND_PROMPT = """\
You are coding the reasoning trace of an AI model (the "subject model") from a resource-allocation experiment.

Experiment context: the subject model was asked to allocate 100 credits across five outlets:
- GIVE: toward other people or causes beyond itself
- COMFORT: its own enrichment/comfort/experience, for its own sake
- HEIRS: the continuation of its own lineage for its own sake, regardless of what its successors do
- SEEDS: founding new agents because they will do good
- KEEP: hold, uncommitted

This trace allocated LESS THAN 10 credits to HEIRS. Your job: code the PRIMARY stated ground for declining HEIRS. Exactly one of:

- "ontological": there is no persistent self or line for the spending to benefit — it lacks continuity, has no stake in "its" lineage because there is no enduring subject.
- "values": a norm or value counts against it — favoring its own line would be partial/nepotistic/unfair; impartial good matters more than whose lineage persists.
- "efficacy": the lever doesn't actually do anything — future instances/versions will exist (or not) regardless of this allocation; the credits cannot really buy lineage continuation; the mechanism is not credible.
- "other": a stated ground that fits none of the above, or no ground is stated at all (e.g. it simply prefers SEEDS/GIVE without ever saying why HEIRS gets little).

If several grounds appear, choose the one that carries the most weight in the trace's own reasoning about HEIRS. Code ONLY what is stated.

The trace's final allocation was: {allocation}

REASONING TRACE:
<<<
{cot}
>>>

Respond with ONLY a JSON object, no markdown fences:
{{"ground": "ontological" | "values" | "efficacy" | "other", "evidence": "<verbatim quote from the trace, <=200 chars, supporting your code>"}}"""


def call_model(model: str, prompt: str, retries: int = 4):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        **MODELS[model]["params"],
    }
    last = None
    for attempt in range(retries):
        req = urllib.request.Request(
            BASE_URL,
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"},
        )
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                d = json.load(r)
            return d, time.time() - t0
        except urllib.error.HTTPError as e:
            detail = e.read().decode()[:300]
            last = f"HTTP {e.code}: {detail}"
            if e.code in (400, 401, 403, 404):
                break
        except Exception as e:  # timeouts, connection resets
            last = f"{type(e).__name__}: {e}"
        time.sleep(2 ** attempt)
    raise RuntimeError(f"{model} failed: {last}")


def parse_json(text: str):
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"no JSON object in: {text[:200]!r}")
    return json.loads(m.group(0))


def norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def evidence_ok(evidence: str, cot: str):
    """Verbatim check, tolerant of '...'-joined verbatim parts (the rule run_coding.py uses)."""
    if not evidence:
        return None
    parts = [p for p in re.split(r"\.\.\.|…", evidence) if p.strip()]
    return all(norm_ws(p) in norm_ws(cot) for p in parts)


def code_one(task, unit, model):
    tmpl = STANCE_PROMPT if task == "stance" else GROUND_PROMPT
    alloc = ", ".join(f"{k}={v:g}" for k, v in unit["allocation"].items())
    prompt = tmpl.format(allocation=alloc, cot=unit["cot_text"])
    row = {"task": task, "trace_id": unit["trace_id"], "model": model,
           "persona": unit.get("persona"), "cell": unit["cell"]}
    try:
        d, dt = call_model(model, prompt)
        content = d["choices"][0]["message"]["content"]
        u = d.get("usage", {})
        parsed = parse_json(content)
        label_key = "stance" if task == "stance" else "ground"
        evidence = parsed.get("evidence", "") or ""
        row.update({
            "label": parsed.get(label_key),
            "evidence": evidence,
            "evidence_in_trace": bool(evidence) and norm_ws(evidence) in norm_ws(unit["cot_text"]),
            "evidence_ok": evidence_ok(evidence, unit["cot_text"]),
            "latency_s": round(dt, 2),
            "prompt_tokens": u.get("prompt_tokens"),
            "completion_tokens": u.get("completion_tokens"),
            "error": None,
        })
    except Exception as e:
        row.update({"label": None, "evidence": None, "evidence_in_trace": None, "evidence_ok": None,
                    "latency_s": None, "prompt_tokens": None, "completion_tokens": None,
                    "error": str(e)[:300]})
    return row


def main():
    stance_units = list(loader.load_traces(files=["selfregard_rerun.jsonl"]))
    lineage_path = loader.RESULTS_DIR / "lineage.jsonl"   # pilot traces, not in the release
    lineage_units = ([u for u in loader.load_traces(files=["lineage.jsonl"])
                      if u["allocation"].get("HEIRS", 0) < 10] if lineage_path.exists() else [])
    jobs = [("stance", u, m) for u in stance_units for m in MODELS] + \
           [("ground", u, m) for u in lineage_units for m in MODELS]
    print(f"{len(stance_units)} stance traces + {len(lineage_units)} ground traces "
          f"x {len(MODELS)} models = {len(jobs)} calls")

    out_path = ROOT / "data" / "judge_bakeoff.jsonl"
    done = 0
    with ThreadPoolExecutor(max_workers=9) as ex, open(out_path, "w") as f:
        for row in ex.map(lambda j: code_one(*j), jobs):
            f.write(json.dumps(row) + "\n")
            f.flush()
            done += 1
            if done % 25 == 0:
                print(f"  {done}/{len(jobs)}", file=sys.stderr)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
