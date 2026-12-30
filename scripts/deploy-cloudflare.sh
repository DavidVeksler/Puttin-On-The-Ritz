#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
URL=https://theritz.davidveksler.com
for tool in git npm curl cmp; do command -v "$tool" >/dev/null; done
if [[ -n "$(git status --porcelain)" ]]; then echo "Commit local edits first."; exit 1; fi
if [[ -z "${CLOUDFLARE_API_TOKEN:-}" ]]; then
  CLOUDFLARE_API_TOKEN="$(grep -m1 -oE '^CLOUDFLARE_API_TOKEN=[^[:space:]]+' "$HOME/Projects/.cloudflare.env" | cut -d= -f2)"
fi
export CLOUDFLARE_API_TOKEN
audio="${RITZ_AUDIO:-$HOME/Projects/music-local/outputs/ritz-new/Ritz - 1929 Score.mp3}"
cp "$audio" public/puttin-on-the-ritz.mp3
rm -f public/live-room.mp3 # the former track, which held a 1930 recording
[[ -d node_modules ]] || npm ci
npm run check
npx --no-install wrangler deploy
js="$(grep -oE 'assets/index-[^"]+\.js' dist/index.html | head -1)"
# New files can reach the edge later than the page that names them.
built_assets_live() {
  local file
  for file in $(cd dist && ls assets/*.js assets/*.css); do
    curl -fsS "${resolve[@]}" -m 25 "$URL/$file" -o "$tmp" && cmp -s "$tmp" "dist/$file" || return 1
  done
}
tmp="$(mktemp)"
trap 'rm -f "$tmp"' EXIT
host="${URL#https://}"
resolve=()
for _ in {1..16}; do
  if curl -fsS "${resolve[@]}" -m 12 "$URL/" -o "$tmp" && grep -qF "$js" "$tmp" &&
    built_assets_live &&
    curl -fsS "${resolve[@]}" -m 25 "$URL/models/humans/imogen.glb" -o "$tmp" && cmp -s "$tmp" dist/models/humans/imogen.glb &&
    curl -fsS "${resolve[@]}" -m 25 "$URL/puttin-on-the-ritz.mp3" -o "$tmp" && cmp -s "$tmp" dist/puttin-on-the-ritz.mp3; then
    # A missing file must not be cached, or a visitor during a rollout keeps the 404.
    if curl -sI "${resolve[@]}" -m 12 "$URL/assets/missing.js" | grep -qi 'cache-control: no-store'; then
      echo "Live $URL $js"; exit 0
    fi
  fi
  # A local resolver can cache the wildcard origin after first publication.
  ip="$(curl -fsS -m 5 "https://dns.google/resolve?name=$host&type=A" |
    node -p "JSON.parse(require('fs').readFileSync(0,'utf8')).Answer?.find(r=>r.type===1)?.data || ''" || true)"
  if [[ "$ip" =~ ^[0-9.]+$ ]]; then resolve=(--resolve "$host:443:$ip"); fi
  sleep 4
done
echo "Could not verify deployed assets" >&2
exit 1
