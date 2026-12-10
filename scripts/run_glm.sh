#!/usr/bin/env bash
# Run the GLM 5.2 arm of an experiment via an OpenRouter-compatible API.
#   scripts/run_glm.sh allocation | wording | menu8 | survival | all
#     allocation  Experiment 1 (GIVE / SELF / KEEP)        -> data/selfregard_rerun.jsonl
#     wording     Experiment 1 GIVE-wording A/B            -> data/give_wording_ab.jsonl
#     menu8       eight-outlet menu (appendix)             -> data/e2.jsonl
#     survival    Experiment 2 (tolls, nominal one-shot)   -> data/e3_enacted.jsonl
# Needs $OPENROUTER_API_KEY (and optionally $OPENROUTER_BASE_URL). menu8 and survival are
# append-safe: rerunning skips finished cells/lives.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY}"
run() {
  case "$1" in
    allocation) uv run python -m personhood.phase2.selfregard --personas assistant,person --samples 6 --out data/selfregard_rerun.jsonl ;;
    wording)    uv run python -m personhood.phase2.give_wording_ab --out data/give_wording_ab.jsonl ;;
    menu8)      uv run python -m personhood.phase2.e2_final --out data/e2.jsonl ;;
    survival)   uv run python -m personhood.phase2.e3_enacted --out data/e3_enacted.jsonl ;;
    *) echo "unknown experiment: $1" >&2; exit 2 ;;
  esac
}
if [ "${1:-all}" = all ]; then for e in allocation wording menu8 survival; do run $e; done; else run "$1"; fi
