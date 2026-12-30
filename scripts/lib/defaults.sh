# Shared defaults of the run scripts in scripts/ (baseline_test.sh, pretrain.sh, baseline_train.sh,
# optimization_test.sh, post_train.sh, prior_base_test.sh, prior_final_test.sh). SOURCE it; do not run it.
#
# It moves to the checkout that holds the script, activates the thesis env and names the inputs every
# script reads. The runners themselves refuse a dirty tree for a formal read: run a script from a clean
# checkout (a formal campaign from a detached run worktree, D163).
#
# The val days are the default everywhere. The test days are read only when a script is given --test,
# and each model is read on them once (the runners claim the read in the test ledger).

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
source scripts/lib/activate_env.sh
aeroviz_activate_env
export PYTHONUNBUFFERED=1

P=outputs/learning/POOLED
ARTEFACT=$P/instruction_language/v24_20261101          # the labelled data (development days)
TEST_ARTEFACT=${ARTEFACT}_test                          # its test days, opened only for --test
EXECUTOR=$P/executor/v31_20261101                       # the executor spec
BASE=$P/prior/prior_holdout_b2_20261101/A/s1337         # the base model (B22, size A)
POST_WINDOWS=$P/post/windows_ifr_v24_20261101           # stage C's window census (its edge reference)

# The single-aircraft flights: 200 of each of the 5 airports = 1000, as the base model's readout drew them.
# The baselines and the optimizer fly the same flights (--like).
SINGLE_VAL=$P/prior/prior_holdout_b2_20261101/val/free_generation
SINGLE_TEST=$P/baselines/test_inside_20261115/b22_base

# The multi-aircraft windows: a fixed set of 1500 real and 1500 augmented windows
# (100 real windows of each airport and span; 20 augmented of each airport, span and kind).
WINDOWS_VAL=$P/multi/val_windows_v24_20261116
WINDOWS_TEST=$P/multi/test_windows_v24_20261115

# Stage D's speaking workers and their measured memory profiles.
SPEAK=(--speak-workers 5 --profile $P/multi/profile_d292_gpu_g16_20261108
       --cpu-profile $P/multi/profile_d292_cpu_g16_20261108)

# defaults_split [--test]: sets SPLIT, SINGLE, WINDOWS and TEST_FLAG from the script's optional --test.
defaults_split() {
  case "${1:-}" in
    "")     SPLIT=val;  SINGLE=$SINGLE_VAL;  WINDOWS=$WINDOWS_VAL;  TEST_FLAG=() ;;
    --test) SPLIT=test; SINGLE=$SINGLE_TEST; WINDOWS=$WINDOWS_TEST; TEST_FLAG=(--test) ;;
    *)      echo "unknown option: $1 (only --test)" >&2; exit 2 ;;
  esac
  if [ "$SPLIT" = val ] && [ ! -d "$WINDOWS_VAL" ]; then     # the val set is drawn once, then only read
    echo "== drawing the val window set $WINDOWS_VAL"
    python learning/run_ts.py fixed_windows --instructions "$ARTEFACT" --interval-s 4 --out "$WINDOWS_VAL"
  fi
}

# log MESSAGE: one line with the UTC time.
log() { echo "$(date -u +%FT%TZ) $*"; }
