#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
for id in "$@"; do
  "${BLENDER5:-blender}" -b --factory-startup --python-exit-code 1 -P tools/light_set.py -- "$id"
done
