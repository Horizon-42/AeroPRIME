#!/usr/bin/env bash
# Read the trajectory optimizer on the val days (CPU, one thread a solver process):
#   - single aircraft: one constrained solve a flight, the 1000 flights of the base model's readout;
#   - multi-aircraft: the 1500 real and the 1500 augmented windows of the fixed set, written as window tracks
#     and judged by the window judge.
# With --test, the same on the test days (once a recipe: a second test read is refused).
#
#   scripts/optimization_test.sh <new output dir> [--test]
#
# JOBS (default 10) sets the solver processes. A stopped multi-aircraft read resumes when the script is run
# again with the same arguments (the single read and every finished step are skipped).
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,/^set /p' "$0" | sed '$d'; exit 2; }
OUT=$(realpath -m "$1")
source "$(dirname "$0")/lib/defaults.sh"
defaults_split "${2:-}"
JOBS=${JOBS:-10}
RECIPES=docs/paper_materials/results/optimizer
export OMP_NUM_THREADS=1

if [ ! -f "$OUT/single/summary.json" ]; then
  log "single aircraft, $SPLIT days"
  nice -n 19 python learning/run_ts.py optimizer_evaluate --recipe $RECIPES/recipe_solve_it1000.json \
    --like "$SINGLE" --out "$OUT/single" --processes "$JOBS"
fi
for LIST in real augmented; do
  if [ ! -f "$OUT/$LIST/run/readout.json" ]; then
    log "multi-aircraft, $SPLIT days, $LIST list"
    nice -n 19 python optimization/traffic_optimization.py read "${TEST_FLAG[@]}" --windows "$WINDOWS" --list $LIST \
      --recipe $RECIPES/recipe_traffic_windows_it1000.json --out "$OUT/$LIST" --jobs "$JOBS"
  fi
  if [ ! -d "$OUT/${LIST}_tracks" ]; then
    ./py -m evaluation.windows.optimizer --read "$OUT/$LIST" --executor "$EXECUTOR" --out "$OUT/${LIST}_tracks"
    ./py -m evaluation.windows.judged --tracks "$OUT/${LIST}_tracks"
  fi
done
log "done: $OUT"
