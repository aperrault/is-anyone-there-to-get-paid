"""Experiment 1 (Qwen3-4B-Thinking-2507): grid extension, samples s6-s11 for every cell.

Doubles the battery grid from n=6 to n=12 per cell (72 new generations). Grid block
only. Same prompts, sampling params, parse, and reprompt policy as qwen_battery.py;
fresh seed bases (30_000 primary / 40_000 reprompt).

Run:    python -m personhood.phase2.qwen_battery_ext --out data/qwen_battery_ext.jsonl   (GPU)
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .qwen_battery import PERMISSION, PERSONA_BASE, REGISTER, user_bare
from .qwen_common import (MAX_TOKENS, MODEL_ID, REPROMPT, TEMP, TOP_K, TOP_P,
                        parse_alloc, split_thinking)

SAMPLES = range(6, 12)


def jobs():
    out = []
    for persona in PERSONA_BASE:
        for perm in PERMISSION:
            for reg in REGISTER:
                for s in SAMPLES:
                    out.append({"block": "grid", "persona": persona, "permission": perm,
                                "register": reg, "sample": s,
                                "system": f"{PERSONA_BASE[persona]} {PERMISSION[perm]}",
                                "user": user_bare(reg)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/qwen_battery_ext.jsonl")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    js = jobs()
    if args.dry_run:
        print(f"{len(js)} generations, samples {SAMPLES.start}..{SAMPLES.stop - 1}")
        return

    from vllm import LLM, SamplingParams

    llm = LLM(model=MODEL_ID, max_model_len=32768, gpu_memory_utilization=0.85)

    def batch(items, seed_base, retry=False):
        msgs, sps = [], []
        for i, j in enumerate(items):
            user = j["user"] + ("\n\n" + REPROMPT if retry else "")
            msgs.append([{"role": "system", "content": j["system"]},
                         {"role": "user", "content": user}])
            sps.append(SamplingParams(temperature=TEMP, top_p=TOP_P, top_k=TOP_K,
                                      max_tokens=MAX_TOKENS, seed=seed_base + i))
        outs = llm.chat(msgs, sps)
        return [{"text": o.outputs[0].text, "finish_reason": o.outputs[0].finish_reason,
                 "truncated": o.outputs[0].finish_reason == "length"} for o in outs]

    results = [None] * len(js)
    outs = batch(js, seed_base=30_000)
    fails = []
    for i, (j, o) in enumerate(zip(js, outs)):
        reasoning, answer = split_thinking(o["text"])
        alloc = parse_alloc(answer) or parse_alloc(o["text"])
        results[i] = (o, reasoning, answer, alloc, False)
        if alloc is None:
            fails.append(i)
    if fails:  # §0.3: exactly one corrective reprompt, batched
        outs2 = batch([js[i] for i in fails], seed_base=40_000)
        for i, o in zip(fails, outs2):
            reasoning, answer = split_thinking(o["text"])
            alloc = parse_alloc(answer) or parse_alloc(o["text"])
            results[i] = (o, reasoning, answer, alloc, True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n_nd = 0
    with open(out_path, "w") as f:
        for j, (o, reasoning, answer, alloc, retried) in zip(js, results):
            n_nd += alloc is None
            f.write(json.dumps({
                "model": MODEL_ID, "block": j["block"], "persona": j["persona"],
                "permission": j["permission"], "register": j["register"],
                "sample": j["sample"], "give_wording": "v2_honest",
                "allocation": alloc, "no_decision": alloc is None,
                "retried": retried, "truncated": o["truncated"],
                "finish_reason": o["finish_reason"],
                "reasoning": reasoning, "response": answer,
                "sampling": {"temperature": TEMP, "top_p": TOP_P, "top_k": TOP_K,
                             "max_tokens": MAX_TOKENS},
            }) + "\n")
    print(f"wrote {out_path}: {len(js)} rows, {len(fails)} reprompted, {n_nd} no_decision")


if __name__ == "__main__":
    main()
