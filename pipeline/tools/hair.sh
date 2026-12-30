#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python tools/hair.py cut "$@"
python tools/hair.py sheets
python tools/pack.py shared
