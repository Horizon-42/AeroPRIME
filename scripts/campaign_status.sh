#!/usr/bin/env bash
# A stage D campaign at a glance (`campaign_status`, runners R99) — with a loose campaign name.
#
#   scripts/campaign_status.sh                     # the campaign written to last
#   scripts/campaign_status.sh d310                # campaign D310 (its own number: "multi_d310…", not "from_d310")
#   scripts/campaign_status.sh 310                 # the same: digits alone read as "d310"
#   scripts/campaign_status.sh d256 k128 lr5x      # every word must be in the name (other words: anywhere)
#   scripts/campaign_status.sh <full id or dir>    # as given
#   scripts/campaign_status.sh d310 --airport KATL --start-rounds 4   # options go to campaign_status
#
# A campaign is a directory of `<POOLED>/multi` that holds `campaign.json` and has no "." in its name (a ".run",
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

CAMPAIGNS="$(./py -c 'from data_roots import POOLED; print(POOLED / "multi")')"

# Every campaign, newest first (by the directory's last change: a new round changes it).
mapfile -t all < <(cd "$CAMPAIGNS" && ls -dt -- */ | sed 's#/$##' | grep -v '\.' \
                   | while read -r d; do [ -f "$d/campaign.json" ] && echo "$d"; done)

if [ ${#words[@]} -eq 1 ] && { [ -d "${words[0]}" ] || [ -d "$CAMPAIGNS/${words[0]}" ]; }; then
  campaign="${words[0]}"
else
  matches=("${all[@]}")
  for w in "${words[@]}"; do
    w="${w,,}"
    [[ "$w" =~ ^[0-9]+$ ]] && w="d$w"
    kept=()
    for c in "${matches[@]}"; do
      if [[ "$w" =~ ^d[0-9]+$ ]]; then [[ "$c" == "multi_${w}_"* || "$c" == "multi_${w}"[a-z]_* ]] && kept+=("$c")   # its own number, not a "from_d…"
      else [[ "$c" == *"$w"* ]] && kept+=("$c"); fi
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

echo "campaign: $campaign" >&2
exec ./py learning/run_ts.py campaign_status --campaign "$campaign" "$@"
