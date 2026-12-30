#!/usr/bin/env bash
# The KAUS multi-aircraft test (the user, 2026-11-15): 1,500 real traffic windows of the held-out airport KAUS (500 of
# each span, no augmented list), drawn once by the window layer's own runner (`fixed_windows --test`, R91) on the KAUS test
# artefact (R92), then one stage D round read once on them (`campaign_test`). This script only runs the two runners in
# order; it draws and flies nothing itself. A set that exists is read, never drawn again.
#
# From a clean checkout at the repository root, after `conda activate aeroviz`:
#   learning/ts_transformer/experiments/kaus_test.sh <campaign dir> <round> <windows dir> <out dir> \
#       <speak workers> <gpu profile> [<cpu profile>]
set -euo pipefail
if [ $# -lt 6 ]; then
  sed -n '2,9p' "$0"; exit 2
fi
CAMPAIGN=$1 ROUND=$2 WINDOWS=$3 OUT=$4 WORKERS=$5 PROFILE=$6 CPU_PROFILE=${7:-}
KAUS=outputs/learning/POOLED/instruction_language/v24_20261101_kaus    # the KAUS test artefact (R92)
PER_SPAN=500                                                            # 3 spans: 1,500 real windows

if [ ! -d "$WINDOWS" ]; then
  echo "== draw $WINDOWS $(date -Is)"
  ./py learning/run_ts.py fixed_windows --test --instructions "$KAUS" --interval-s 4 --per-airport "$PER_SPAN" \
    --augmented-per-airport 0 --out "$WINDOWS"
fi
echo "== read round $ROUND of $CAMPAIGN on $WINDOWS (real) $(date -Is)"
./py learning/run_ts.py campaign_test --campaign "$CAMPAIGN" --round "$ROUND" --windows "$WINDOWS" --list real --test \
  --out "$OUT" --speak-workers "$WORKERS" --profile "$PROFILE" ${CPU_PROFILE:+--cpu-profile "$CPU_PROFILE"}
echo "== done $(date -Is)"
