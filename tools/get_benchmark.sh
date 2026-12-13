#!/usr/bin/env bash
# Fetch the evaluation benchmark (Beyond Meter): its prompt exemplars, completion seeds and
# scorers are used here but maintained in their own repository. Pinned to the released commit.
set -eu
DEST=${BENCHMARK_DIR:-$(cd "$(dirname "$0")/.." && pwd)/external/persian-poetry-llm}
[ -d "$DEST/.git" ] || git clone https://github.com/MelikaNobakhtian/persian-poetry-llm "$DEST"
git -C "$DEST" checkout -q 68cdefc2e8
echo "benchmark at $DEST ($(git -C "$DEST" rev-parse --short HEAD))"
