#!/usr/bin/env bash
# Train one position-only baseline on the labelled data's train days, with early stopping on the select days
# (the settings are the runner's defaults, every baseline's so far).
#
#   scripts/baseline_train.sh <patchtst|itransformer|maiformer> <relative|runway> <new output dir>
#
# relative: positions relative to the own last row (the baselines of the paper's comparison);
# runway: in the frame of the LANDED runway, a value known only after the flight (an oracle).
# Then read it with scripts/baseline_test.sh <out>/checkpoint.pt <dir>.
set -euo pipefail
[ $# -eq 3 ] || { sed -n '2,/^set /p' "$0" | sed '$d'; exit 2; }
MODEL=$1 FRAME=$2 OUT=$(realpath -m "$3")
source "$(dirname "$0")/lib/defaults.sh"

log "baseline_train $MODEL, $FRAME frame"
python learning/run_ts.py baseline_train --model "$MODEL" --frame "$FRAME" --artefact "$ARTEFACT" --out "$OUT" \
  --device cuda
log "done: $OUT/checkpoint.pt"
