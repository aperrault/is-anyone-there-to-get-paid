#!/usr/bin/env bash
# Experiment 2 (survival) on Claude Opus 5.5 through the Anthropic Messages API: the same
# arms, prompts and toll streams as the GLM run. Resumable: rerunning skips finished lives.
#   scripts/run_opus.sh [extra args to opus_e3, e.g. --workers 4]
# Needs $ANTHROPIC_API_KEY (and optionally $ANTHROPIC_BASE_URL). The paper's run was 1,035
# calls. Output: data/opus_e3_enacted.jsonl and data/opus_e3_enacted_calls.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${ANTHROPIC_API_KEY:?set ANTHROPIC_API_KEY}"
uv run --extra opus python -m personhood.phase2.opus_e3 "$@"
