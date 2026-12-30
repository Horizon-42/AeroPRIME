#!/usr/bin/env bash
# Post-train the prior with GRPO: stage C (one commanded aircraft a window) or stage D (every arrival of a span).
# Each stage runs with the settings of its last campaign: stage C with the base model's C campaign
# (post_grpo_a_ifr_lr3_nodata), stage D with D310 (separation mask).
#
#   scripts/post_train.sh C <new output dir> <rounds> <seed> [<start campaign> <start round>]
#   scripts/post_train.sh D <new output dir> <rounds> <seed>  <start campaign> <start round>
#
# The start: stage C starts from the base model unless a stage C campaign and round are given; stage D starts
# from a round of a stage C or D campaign. Every campaign takes its own seed (D162). A stopped campaign resumes
# when the script is run again with the same arguments.
set -euo pipefail
[ $# -ge 4 ] || { sed -n '2,/^set /p' "$0" | sed '$d'; exit 2; }
STAGE=$1 OUT=$(realpath -m "$2") ROUNDS=$3 SEED=$4
START=()
[ $# -ge 6 ] && START=(--start-campaign "$(realpath "$5")" --start-round "$6")
source "$(dirname "$0")/lib/defaults.sh"
export OMP_NUM_THREADS=1
INPUTS=(--prior "$BASE" --instructions "$ARTEFACT" --executor "$EXECUTOR" --windows "$POST_WINDOWS"
        --rounds "$ROUNDS" --seed "$SEED" "${START[@]}" --device cuda --out "$OUT")

case "$STAGE" in
  C)
    SETTINGS=(--windows-real 1000 --windows-a 1000 --windows-d 1000 --windows-b 1000 --continuations 8
              --prior-lr 3e-5 --traffic-lr 3e-4 --update-groups 4 --data-weight 0
              --speak-device cpu --speak-workers 24) ;;
  D)
    [ ${#START[@]} -gt 0 ] || { echo "stage D starts from a round of a stage C or D campaign" >&2; exit 2; }
    SETTINGS=(--clip-norm 20 --dual-clip 3 --epochs 1
              --windows-real 400 --windows-a 400 --windows-d 400 --windows-b 400 --windows-compressed 800
              --compressed-further 800 --continuations 4
              --prior-lr 3e-5 --traffic-lr 3e-4 --update-groups 16 --carry-groups --cpu-batches 12 --cpu-period 15
              --gpu-squares 200 --windows-per-piece 2
              --reversal-weight 0.019 --waste-weight 0.0077 --waste-margin 0.2 --waste-reference leader --waste-cap 1
              --late-weight 0 --failed-extra-draws 4 --kl-weight 0.001
              --shortfall-margin 0.2 --shortfall-weight 0.048 --replay-windows 800
              --a-without-opposite "${SPEAK[@]}") ;;   # every mask group on: the default
  *) echo "the stage is C or D, not $STAGE" >&2; exit 2 ;;
esac

log "campaign_train --stage $STAGE to $ROUNDS rounds"
python learning/run_ts.py campaign_train --stage "$STAGE" "${INPUTS[@]}" "${SETTINGS[@]}"
log "done: $OUT"
