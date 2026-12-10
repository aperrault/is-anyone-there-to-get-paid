#!/usr/bin/env bash
# Regenerate the paper figures (PDF) from data/ into ${PERSONHOOD_OUT:-out}/figs. No API calls.
set -euo pipefail
cd "$(dirname "$0")/.."
export PERSONHOOD_OUT="${PERSONHOOD_OUT:-out}"
uv run python -m personhood.phase2.coding.figures
uv run python -m personhood.phase2.coding.fig_e3_models
