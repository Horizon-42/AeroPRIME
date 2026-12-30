#!/usr/bin/env bash
# Re-download the official TCDS documents listed in README.md into this folder (PDFs are git-ignored).
# An existing file is never overwritten; the sha256 of each file is printed to check against README.md.
#
#   bash docs/literature/aircraft_performance/official/download.sh
set -u

D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UA='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36'
rc=0

get() {  # get <file name> <url>
    local out="$D/$1"
    if [ ! -s "$out" ]; then
        curl -fsSL -A "$UA" -o "$out" "$2" || { echo "FAILED   $1" >&2; rm -f "$out"; rc=1; return; }
    fi
    printf '%-52s %s\n' "$1" "$(shasum -a 256 "$out" | cut -d' ' -f1)"
}

get FAA_Order_8110.4C_CHG_7_Type_Certification.pdf https://www.faa.gov/documentLibrary/media/Order/Order_8110.4C_CHG_7.pdf
get FAA_Order_8110.121_TCDS_Notes.pdf https://www.faa.gov/documentLibrary/media/Order/FAA_Order_8110.121.pdf
get EASA_Easy_Access_Rules_Part21_Rev_2025-11.pdf https://www.easa.europa.eu/en/downloads/20143/en
exit $rc
