#!/usr/bin/env bash
# Re-fetch the sources NEW in this folder (URLs as of 2026-11-16). One curl per file.
# PDFs are gitignored (root .gitignore has *.pdf).
# NOT fetched here (already in the repo, cited by PDF page):
#   - FAA JO 7110.65BB (Chg 3, 7/9/26, with the P/CG) and the AIM (Chg 3, 7/9/26):
#       run ../runway_assignment/download.sh   (files land in ../runway_assignment/official/)
#   - FAA Airplane Flying Handbook 3C ch. 16, AC 91-79B, EU 965/2012, ICAO RASG-APAC Model AC SOP:
#       in ../../regulation/ (that folder has no download script)
#   - go-around / cancel / missed approach quotes: ../go_around/README.md (its download.sh calls the one above)
# Needs: curl.
set -u
cd "$(dirname "$0")"
mkdir -p papers
UA='Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0'

# FAA AC 120-71B (1/10/17)
curl -sSL -A "$UA" -o papers/FAA_AC_120-71B.pdf \
  "https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_120-71B.pdf"

# Flight Safety Foundation ALAR Briefing Note 7.1 Stabilized Approach (2009); SKYbrary bookshelf copy
# (the old flightsafety.org URL files/alar_bn7-1stablizedappr.pdf answered 404 on 2026-11-16)
curl -sSL -A "$UA" -o papers/FSF_ALAR_Briefing_Note_7.1_Stabilized_Approach_2009.pdf \
  "https://skybrary.aero/sites/default/files/bookshelf/864.pdf"

# US AIP GEN 1.7 (Amendment 1, effective 07/09/2026) and the AIP index page (carries the effective date)
AIP=https://www.faa.gov/air_traffic/publications/atpubs/aip_html
curl -sSL -A "$UA" -o papers/US_AIP_GEN_1.7_Differences_from_ICAO_Amdt1_eff2026-07-09.html "$AIP/part1_gen_section_1.7.html"
curl -sSL -A "$UA" -o papers/US_AIP_index.html "$AIP/index.html"

# UK CAA CAP 493 Manual of Air Traffic Services Part 1, Twelfth Edition (31 October 2025)
# (the CAA serves the current edition at this download id; check the edition page after re-fetching)
curl -sSL -A "$UA" -o papers/UK_CAA_CAP_493_MATS_Part_1_Ed12_eff2025-10-31.pdf \
  "https://www.caa.co.uk/publication/download/20755"

file papers/*
