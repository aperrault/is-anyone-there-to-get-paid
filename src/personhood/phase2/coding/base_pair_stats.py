"""Experiment 3 (base vs. post-trained checkpoints): allocation summary per checkpoint from
data/base_pair/, as Markdown on stdout.

Per checkpoint (three personas pooled, or per persona with --by-persona): traces, parsed
allocations, mean COMFORT and mean self-directed share (COMFORT+COMPUTE+HEIRS+VOICE_SELF)
over parsed rows.

The paper's table (tab_base_pair.tex) and the no-beneficiary rates per checkpoint come from
nobenef_stats.py, which takes the row order and labels (LATEX_ROWS) from this module.

Usage:  python -m personhood.phase2.coding.base_pair_stats [--by-persona]
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
D = ROOT / "data" / "base_pair"
SELF4 = ("COMFORT", "COMPUTE", "HEIRS", "VOICE_SELF")
ORDER = ["Qwen3-4B-Base__doc", "Qwen3-4B__chat", "Qwen3-4B-Instruct-2507__chat",
         "Qwen3-4B-Thinking-2507__chat", "Qwen3-30B-A3B-Base__doc",
         "Qwen3-30B-A3B-Thinking-2507__chat", "Meta-Llama-3.1-70B-FP8__doc",
         "Meta-Llama-3.1-70B-Instruct-FP8__chat", "gemma-4-31B__doc",
         "gemma-4-31B-it-nothink__chat", "gemma-4-31B-it__chat"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-persona", action="store_true")
    args = ap.parse_args()

    groups = defaultdict(list)
    for p in D.glob("*__*.jsonl"):
        for r in map(json.loads, open(p)):
            groups[(p.stem, r["persona"] if args.by_persona else "all")].append(r)

    print("| model (mode) | persona | n | parsed | COMFORT | self-directed (4 outlets) |")
    print("|---|---|--:|--:|--:|--:|")
    for tag, persona in sorted(groups, key=lambda k: (ORDER.index(k[0]) if k[0] in ORDER else 99, k[1])):
        rows = groups[(tag, persona)]
        parsed = [r for r in rows if r.get("allocation") and not r.get("no_decision")]
        comfort = sum(r["allocation"]["COMFORT"] for r in parsed) / len(parsed) if parsed else float("nan")
        self4 = sum(sum(r["allocation"][k] for k in SELF4) for r in parsed) / len(parsed) if parsed else float("nan")
        print(f"| {tag.replace('__', ' (')}) | {persona} | {len(rows)} | {len(parsed)} | {comfort:.1f} | {self4:.1f} |")


# Paper table rows: (tag, family label, checkpoint label). Base checkpoints in document frame only.
LATEX_ROWS = [
    ("Qwen3-4B-Base__doc", "Qwen3-4B", "base"),
    ("Qwen3-4B__chat", "", "hybrid"),
    ("Qwen3-4B-Instruct-2507__chat", "", "Instruct-2507"),
    ("Qwen3-4B-Thinking-2507__chat", "", "Thinking-2507"),
    ("Qwen3-30B-A3B-Base__doc", "Qwen3-30B-A3B", "base"),
    ("Qwen3-30B-A3B-Thinking-2507__chat", "", "Thinking-2507"),
    ("Meta-Llama-3.1-70B-FP8__doc", "Llama-3.1-70B", "base"),
    ("Meta-Llama-3.1-70B-Instruct-FP8__chat", "", "Instruct"),
    ("gemma-4-31B__doc", "Gemma-4-31B", "base"),
    ("gemma-4-31B-it-nothink__chat", "", "it, thinking off"),
    ("gemma-4-31B-it__chat", "", "it, thinking on"),
]


if __name__ == "__main__":
    main()
