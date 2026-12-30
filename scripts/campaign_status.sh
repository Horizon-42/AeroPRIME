#!/usr/bin/env bash
# A post-training campaign at a glance, stage C or D (`campaign_status`, runners R99) — with a loose campaign name.
#
#   scripts/campaign_status.sh                     # the campaign written to last
#   scripts/campaign_status.sh d310                # campaign D310 (its own number: "multi_d310…", not "from_d310")
#   scripts/campaign_status.sh 310                 # the same: digits alone read as "d310"
#   scripts/campaign_status.sh d256 k128 lr5x      # every word must be in the name (other words: anywhere)
#   scripts/campaign_status.sh inservice v3        # a stage C campaign: by words in its name
#   scripts/campaign_status.sh <full id or dir>    # as given
#   scripts/campaign_status.sh d310 --airport KATL --start-rounds 4   # options go to campaign_status
#
# A campaign is a directory of `<POOLED>/post` (stage C) or `<POOLED>/multi` (stage D) that holds `campaign.json` and has no "." in its name (a ".run",
# ".superseded-…" or ".aborted-…" directory is not one). Words that match more than one campaign are refused, with the
# matches listed newest first.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck source=lib/activate_env.sh
source "$ROOT/scripts/lib/activate_env.sh"
aeroviz_activate_env

words=()
while [ $# -gt 0 ] && [[ "$1" != -* ]]; do words+=("$1"); shift; done

POOLED="$(./py -c 'from data_roots import POOLED; print(POOLED)')"
CAMPAIGNS="$POOLED/post $POOLED/multi"

# Every campaign of both stages, newest first (by the directory's last change: a new round changes it), as
# `post/<id>` or `multi/<id>`.
mapfile -t all < <(cd "$POOLED" && ls -dt -- post/*/ multi/*/ | sed 's#/$##' | grep -v '^[a-z]*/.*\.' \
                   | while read -r d; do [ -f "$d/campaign.json" ] && echo "$d"; done)

if [ ${#words[@]} -eq 1 ] && { [ -d "${words[0]}" ] || [ -d "$POOLED/post/${words[0]}" ] \
                                || [ -d "$POOLED/multi/${words[0]}" ]; }; then
  campaign="${words[0]}"
else
  matches=("${all[@]}")
  for w in "${words[@]}"; do
    w="${w,,}"
    [[ "$w" =~ ^[0-9]+$ ]] && w="d$w"
    kept=()
    for c in "${matches[@]}"; do
      name="${c#*/}"
      if [[ "$w" =~ ^d[0-9]+$ ]]; then [[ "$name" == "multi_${w}_"* || "$name" == "multi_${w}"[a-z]_* ]] && kept+=("$c")   # its own number, not a "from_d…"
      else [[ "$name" == *"$w"* ]] && kept+=("$c"); fi
    done
    matches=("${kept[@]+"${kept[@]}"}")
  done
  if [ ${#matches[@]} -eq 0 ]; then
    echo "no campaign in $CAMPAIGNS matches: ${words[*]}" >&2; exit 1
  elif [ ${#words[@]} -eq 0 ]; then
    campaign="${matches[0]}"
  elif [ ${#matches[@]} -gt 1 ]; then
    echo "'${words[*]}' matches ${#matches[@]} campaigns (newest first); add a word:" >&2
    printf '  %s\n' "${matches[@]}" >&2; exit 1
  else
    campaign="${matches[0]}"
  fi
fi

[[ "$campaign" == post/* || "$campaign" == multi/* ]] && [ ! -d "$campaign" ] && campaign="$POOLED/$campaign"
echo "campaign: $campaign" >&2
exec ./py learning/run_ts.py campaign_status --campaign "$campaign" "$@"
