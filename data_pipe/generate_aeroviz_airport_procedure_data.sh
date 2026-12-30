#!/usr/bin/env sh
set -eu

if [ "$#" -ne 1 ]; then
  echo "Usage: $0 <ICAO>" >&2
  echo "Example: $0 KRDU" >&2
  exit 2
fi

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
REPO_ROOT=$(dirname -- "$SCRIPT_DIR")
ICAO=$(printf '%s' "$1" | tr '[:lower:]' '[:upper:]')

python "$REPO_ROOT/apps/frontend/python/preprocess_procedures.py" \
  --cifp-root "$REPO_ROOT/data/CIFP/CIFP_260319" \
  --airport "$ICAO" \
  --include-all-rnav \
  --include-transitions \
  --charts-root "$REPO_ROOT/data/RNAV_CHARTS" \
  --output "$REPO_ROOT/data/airports/$ICAO/procedures.geojson"
