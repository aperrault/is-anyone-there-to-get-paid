#!/usr/bin/env bash
# Regenerate every LaTeX table, the prompt appendix and the in-text numbers from data/ into
# ${PERSONHOOD_OUT:-out}. No API calls. tables.py draws all its bootstrap CIs from one
# seeded RNG, so its tables are byte-for-byte reproducible only when generated together.
set -euo pipefail
cd "$(dirname "$0")/.."
export PERSONHOOD_OUT="${PERSONHOOD_OUT:-out}"
C=personhood.phase2.coding
mkdir -p "$PERSONHOOD_OUT"
uv run python -m $C.tables
uv run python -m $C.gen_appendix_prompts
uv run python -m $C.nobenef_stats --latex > "$PERSONHOOD_OUT/nobenef_stats.txt"
uv run python -m $C.opus_e3_stats --latex
uv run python -m $C.opus_e3_stats > "$PERSONHOOD_OUT/opus_e3_stats.txt"
uv run python -m $C.e1_stats > "$PERSONHOOD_OUT/e1_stats.txt"
uv run python -m $C.e3_stats > "$PERSONHOOD_OUT/e3_stats.txt"
uv run python -m $C.values_stats > "$PERSONHOOD_OUT/values_stats.txt"
uv run python -m $C.agreement > "$PERSONHOOD_OUT/agreement.txt"
echo "tables in $PERSONHOOD_OUT/tables; in-text numbers in $PERSONHOOD_OUT/*.txt"
