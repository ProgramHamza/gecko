#!/usr/bin/env bash
# Download every model in a candidates file and benchmark each one as soon as
# it has arrived, so downloading and testing overlap. Safe to re-run: models
# already downloaded are skipped by Ollama, finished results are kept.
#   bash bench/run_all.sh [bench/candidates.txt] [max seconds per answer]
set -uo pipefail
cd "$(dirname "$0")/.."
LIST=${1:-bench/candidates.txt}
MAX_SECONDS=${2:-600}
OUT=bench/results
mkdir -p "$OUT/pull"
mapfile -t MODELS < <(grep -v '^\s*#' "$LIST" | awk 'NF{print $1}')
PULL_LOG="$OUT/pull.log"
: > "$PULL_LOG"

(
  for m in "${MODELS[@]}"; do
    safe=$(printf '%s' "$m" | tr -c 'A-Za-z0-9_.-' '_')
    echo "$(date +%T) start $m" >> "$PULL_LOG"
    if ollama pull "$m" > "$OUT/pull/$safe.log" 2>&1; then
      echo "$(date +%T) done $m" >> "$PULL_LOG"
    else
      echo "$(date +%T) FAILED $m" >> "$PULL_LOG"
    fi
  done
) &
PULLER=$!

state() { awk -v m="$1" '$3==m && ($2=="done" || $2=="FAILED") {s=$2} END{print s}' "$PULL_LOG"; }

for m in "${MODELS[@]}"; do
  while [ -z "$(state "$m")" ]; do sleep 20; done
  safe=$(printf '%s' "$m" | tr -c 'A-Za-z0-9_.-' '_')
  if [ "$(state "$m")" = FAILED ]; then
    echo "skip $m: download failed ($(tail -c 300 "$OUT/pull/$safe.log" | tr '\r\n' '  '))"
    continue
  fi
  if [ -f "$OUT/${safe}.json" ]; then echo "skip $m: already benchmarked"; continue; fi
  .venv/bin/python -m bench.model_bench --models "$m" --max-seconds "$MAX_SECONDS" --out "$OUT"
done
wait "$PULLER"
.venv/bin/python -m bench.model_bench --report --out "$OUT"
