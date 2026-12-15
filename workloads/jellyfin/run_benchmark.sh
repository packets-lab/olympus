#!/usr/bin/env bash
set -euo pipefail

URL="${JELLYFIN_URL:?Set JELLYFIN_URL to your media item URL}"
LABEL="${1:-baseline-linux}"
DURATION="${DURATION:-180}"

exec .venv/bin/python jellyfin_client_benchmark.py \
  --url "$URL" \
  --auth auth.json \
  --duration "$DURATION" \
  --label "$LABEL" \
  --manual-play
