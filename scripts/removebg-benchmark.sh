#!/usr/bin/env sh
set -eu

if [ "$#" -ne 2 ]; then
  echo "usage: REMOVE_BG_API_KEY=... scripts/removebg-benchmark.sh input-image output-png" >&2
  exit 1
fi

if [ -z "${REMOVE_BG_API_KEY:-}" ]; then
  echo "REMOVE_BG_API_KEY is required" >&2
  exit 1
fi

curl -sS -f \
  -H "X-Api-Key: ${REMOVE_BG_API_KEY}" \
  -F "image_file=@$1" \
  -F "size=auto" \
  https://api.remove.bg/v1.0/removebg \
  -o "$2"
