#!/usr/bin/env bash
# Runs every timed section for one build, one at a time, and reports each result.
# bash scripts/bench/suite.sh <dist> <label> [profiles]
set -euo pipefail
cd "$(dirname "$0")/../.."
for profile in ${3:-desktop phone}; do
  for section in interact launch loop; do
    node scripts/bench/run.mjs --dist "$1" --label "$2" --profile "$profile" --only "$section" ${BENCH_ARGS:-}
  done
done
