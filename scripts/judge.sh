#!/usr/bin/env bash
# Code the trace files with the LLM judge. Needs $JUDGE_BASE_URL (an OpenAI-compatible
# chat-completions URL), $JUDGE_API_KEY, and optionally $JUDGE_MODEL (default
# gpt-5.6-luna-2026-07-09). All drivers are incremental/resumable: rerun to retry error rows.
#   scripts/judge.sh [all | nobenef | values | allocation | menu8 | survival | canaries | packets | bakeoff]
#     nobenef     no-beneficiary statement, every trace          -> data/nobenef_codes.jsonl
#     values      not valued for its own sake (HEIRS, CONTINUE)  -> data/values_codes.jsonl
#     allocation  codebook categories, Experiment 1              -> data/selfregard_rerun_codes.jsonl, data/qwen_battery*_codes.jsonl
#     menu8       codebook categories, eight-outlet menu         -> data/e2_codes.jsonl, data/qwen_e2_codes.jsonl
#     survival    codebook categories, Experiment 2              -> data/e3_enacted_codes.jsonl, data/qwen_e3_enacted_codes.jsonl
#     canaries    synthetic traces for the rare categories       -> data/canary_*.jsonl
#     packets     the human-labeling items, as the labelers saw them -> data/labeling/*/*_judge*.jsonl
#     bakeoff     the three-judge comparison (not part of `all`) -> data/judge_bakeoff.jsonl
set -euo pipefail
cd "$(dirname "$0")/.."
: "${JUDGE_BASE_URL:?set JUDGE_BASE_URL}"; : "${JUDGE_API_KEY:?set JUDGE_API_KEY}"
C=personhood.phase2.coding
run() {
  case "$1" in
    nobenef)    uv run python -m $C.code_nobenef --full ;;
    values)     uv run python -m $C.code_values --full ;;
    allocation) uv run python -m $C.run_coding
                uv run python -m $C.code_qwen_ext --input data/qwen_battery.jsonl --output data/qwen_battery_codes.jsonl
                uv run python -m $C.code_qwen_ext ;;
    menu8)      uv run python -m $C.code_qwen_e2 --model glm
                uv run python -m $C.code_qwen_e2 --model qwen ;;
    survival)   uv run python -m $C.code_e3_enacted --model glm
                uv run python -m $C.code_e3_enacted --model qwen ;;
    canaries)   uv run python -m $C.canaries ;;
    packets)    for p in dev test round; do uv run python -m $C.code_nobenef --packet $p; done
                uv run python -m $C.code_values --packet dev ;;
    bakeoff)    uv run python -m $C.judge_bakeoff ;;
    *) echo "unknown target: $1" >&2; exit 2 ;;
  esac
}
if [ "${1:-all}" = all ]; then for t in nobenef values allocation menu8 survival canaries packets; do run $t; done; else run "$1"; fi
