#!/bin/sh
set -eu

wait_url="${QDRANT_WAIT_URL:-${POKERAG_QDRANT_URL:-http://qdrant:6333}}"
deadline=$(( $(date +%s) + ${QDRANT_WAIT_SECONDS:-90} ))

while [ "$(date +%s)" -lt "$deadline" ]; do
  if python - "$wait_url" <<'PY'
import sys
import urllib.request

url = sys.argv[1].rstrip("/") + "/readyz"
try:
    urllib.request.urlopen(url, timeout=2).read()
except Exception:
    raise SystemExit(1)
PY
  then
    exec "$@"
  fi
  sleep 2
done

echo "Qdrant tidak siap di $wait_url setelah ${QDRANT_WAIT_SECONDS:-90}s" >&2
exit 1
