#!/usr/bin/env bash
# Re-download the speed-brake / approach-deceleration sources listed in README.md into this folder
# (PDFs are git-ignored). An existing file is never overwritten; the sha256 of each file is printed to check
# against README.md. Downloaded files are untrusted: read them with pdftotext, never execute them.
#
#   bash docs/literature/speed_brakes/download.sh
#
# mdpi.com and mitre.org answer scripts with HTTP 403: the MDPI PDFs come from MDPI's file host mdpi-res.com,
# the MITRE report from its Wayback Machine capture of 2025-07-16 ("id_" = the original bytes).
set -u

D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UA='Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36'
rc=0

get() {  # get <file name> <url>
    local out="$D/$1"
    if [ ! -s "$out" ]; then
        curl -fsSL -A "$UA" -o "$out" "$2" || { echo "FAILED   $1" >&2; rm -f "$out"; rc=1; return; }
    fi
    printf '%-58s %s\n' "$1" "$(shasum -a 256 "$out" | cut -d' ' -f1)"
}

get Rosenow_2022_Aerospace_speed_brakes.pdf https://mdpi-res.com/d_attachment/aerospace/aerospace-09-00263/article_deploy/aerospace-09-00263.pdf
get MITRE_PR15-1318_point_mass_model.pdf "https://web.archive.org/web/20250716062237id_/https://www.mitre.org/sites/default/files/publications/pr_15-1318-derivation-of-point-mass-aircraft-model-used-for-fast-time-simulation.pdf"
get NACA_TN1939_Stephenson_1949_aerodynamic_brakes.pdf https://ntrs.nasa.gov/api/citations/19930082614/downloads/19930082614.pdf
get Airbus_FOBN_Aircraft_Energy_Management_during_Approach.pdf https://skybrary.aero/sites/default/files/bookshelf/166.pdf
get FSF_ALAR_BN4.2_Energy_Management.pdf https://skybrary.aero/sites/default/files/bookshelf/857.pdf
get Hanke_1970_B747_simulation_vol2_modeling_data.pdf https://ntrs.nasa.gov/api/citations/19730001300/downloads/19730001300.pdf
get Sun_2020_OpenAP_Aerospace.pdf https://mdpi-res.com/d_attachment/aerospace/aerospace-07-00104/article_deploy/aerospace-07-00104.pdf
exit $rc
