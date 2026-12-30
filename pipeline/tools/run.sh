#!/usr/bin/env bash
# Run on a prepared set of fitted heads with npm run dev serving the bench.
set -euo pipefail
cd "$(dirname "$0")/.."
[[ $# -gt 0 ]] || { echo "Pass one or more character ids"; exit 1; }
for id in "$@"; do
  [[ $id =~ ^[A-Za-z0-9_-]+$ ]] || exit 1
  mkdir -p "out/$id"
  if [[ ! -f "out/$id/three_quarter_right-lights.npz" ]]; then
    bash tools/light_all.sh "$id"
  fi
  "${KTX_BIN:+$KTX_BIN/}ktx" extract --transcode rgba8 --level 0 "baseline/public/textures/humans/$id-color.ktx2" "out/$id/body.png"
done
bash tools/hair.sh
python tools/lids.py "$@"
python tools/hair.py skull "$@"
for id in "$@"; do python tools/face_map.py "$id" own; done
python tools/pack.py "$@"
python tools/gate.py list "$@"
node tools/shoot.mjs out/gate.json 1024
python tools/gate.py score "$@"
