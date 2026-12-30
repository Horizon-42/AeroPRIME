#!/usr/bin/env bash
# Re-fetch the sources of established_and_wide_parallels.md (README section 9). URLs as of 2026-11-02.
# One curl per file; PDFs and HTML are gitignored like the rest of papers/.
# Not fetched here (cross-linked instead): the 7110.65BB / 7210.3EE / AIM consolidated PDFs and ICAO Doc 9643
# (SOIR) in ../runway_assignment/official/ (run ../runway_assignment/download.sh).
# Needs: curl; ghostscript (gs) for the excerpts.
# The d-TPP plates and the Chart Supplement page are cycle-bound: cycle 2611 (d-TPP 0901Z 2026-10-29 to
# 0901Z 2026-11-26; Chart Supplement 29 OCT 2026 to 24 DEC 2026). Once that cycle has expired aeronav.faa.gov
# no longer serves it; change the cycle below and re-read the chart notes.
set -u
cd "$(dirname "$0")"
mkdir -p papers
UA='Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0'
ATC=https://www.faa.gov/air_traffic/publications/atpubs/atc_html
FOA=https://www.faa.gov/air_traffic/publications/atpubs/foa_html
PCG=https://www.faa.gov/air_traffic/publications/atpubs/pcg_html
AIM=https://www.faa.gov/air_traffic/publications/atpubs/aim_html
ORD=https://www.faa.gov/documentLibrary/media/Order
OND=https://www.faa.gov/regulations_policies/orders_notices/index.cfm/go/document.current/documentNumber
IPH=https://www.faa.gov/sites/faa.gov/files/regulations_policies/handbooks_manuals/aviation/instrument_procedures_handbook
ACS=https://www.faa.gov/training_testing/testing/acs
CYCLE=2611
DTPP=https://aeronav.faa.gov/d-tpp/$CYCLE

# --- AIM, Change 3 (eff. 2026-07-09), HTML --------------------------------------------------------------
curl -sSL -A "$UA" -o papers/AIM_index.html                                              "$AIM/index.html"
curl -sSL -A "$UA" -o papers/AIM_chap1_section_1_Navigation_Aids.html                    "$AIM/chap1_section_1.html"
curl -sSL -A "$UA" -o papers/AIM_chap5_section_4_Arrival_Procedures.html                 "$AIM/chap5_section_4.html"
curl -sSL -A "$UA" -o papers/AIM_chap5_section_5_Pilot_Controller_Roles_and_Responsibilities.html "$AIM/chap5_section_5.html"

# --- 7110.65BB / 7210.3EE / P/CG, Change 3 (also in download.sh except PCG n) -------------------------
curl -sSL -A "$UA" -o papers/7110.65BB_index.html                       "$ATC/index.html"
curl -sSL -A "$UA" -o papers/7110.65BB_chap5_section_9_Radar_Arrivals.html "$ATC/chap5_section_9.html"
curl -sSL -A "$UA" -o papers/7210.3EE_index.html                        "$FOA/"
curl -sSL -A "$UA" -o papers/7210.3EE_chap10_section_4_Services.html    "$FOA/chap10_section_4.html"
for L in e f n p s; do
  curl -sSL -A "$UA" -o "papers/PCG_glossary-$L.html" "$PCG/glossary-$L.html"
done

# --- edition / status evidence ----------------------------------------------------------------------------
curl -sSL -A "$UA" -o papers/FAA_IPH_landing_page.html "https://www.faa.gov/regulations_policies/handbooks_manuals/aviation/instrument_procedures_handbook"
curl -sSL -A "$UA" -o papers/FAA_Order_8260.3_current_status.html  "$OND/8260.3"
curl -sSL -A "$UA" -o papers/FAA_Order_8200.1_current_status.html  "$OND/8200.1"
curl -sSL -A "$UA" -o papers/FAA_Order_8260.19_current_status.html "$OND/8260.19"
curl -sSL -A "$UA" -o papers/FAA_dTPP_search_SMF_cycle$CYCLE.html \
  "https://www.faa.gov/air_traffic/flight_info/aeronav/digital_products/dtpp/search/results/?ident=SMF"
curl -sSL -A "$UA" -o papers/FAA_Chart_Supplement_search_SMF_cycle$CYCLE.html \
  "https://www.faa.gov/air_traffic/flight_info/aeronav/digital_products/dafd/search/results/?cycle=$CYCLE&ident=SMF&navaid="

# --- Airman Certification Standards (whole files, small) --------------------------------------------------
curl -sSL -A "$UA" -o papers/FAA-S-ACS-8C_Instrument_Rating_Airplane_ACS_2023-11.pdf "$ACS/instrument_rating_airplane_acs_8.pdf"
curl -sSL -A "$UA" -o papers/FAA-S-ACS-11A_ATP_Airplane_ACS_2023-11.pdf             "$ACS/atp_airplane_acs_11.pdf"

# --- KSMF: d-TPP cycle 2611 approach plates (all 14 IAPs) and the Chart Supplement page --------------------
for P in IL17L:ILS_or_LOC_RWY_17L IL17R:ILS_or_LOC_RWY_17R IL35L:ILS_or_LOC_RWY_35L \
         I17RSAC1:ILS_RWY_17R_SA_CAT_I I17RC2_3:ILS_RWY_17R_CAT_II-III I17LSAC2:ILS_RWY_17L_SA_CAT_II \
         RY17L:RNAV_GPS_Y_RWY_17L RY17R:RNAV_GPS_Y_RWY_17R RY35L:RNAV_GPS_Y_RWY_35L RY35R:RNAV_GPS_Y_RWY_35R \
         RRZ17L:RNAV_RNP_Z_RWY_17L RRZ17R:RNAV_RNP_Z_RWY_17R RRZ35L:RNAV_RNP_Z_RWY_35L RRZ35R:RNAV_RNP_Z_RWY_35R; do
  code=${P%%:*}; name=${P#*:}
  curl -sSL -A "$UA" -o "papers/FAA_dTPP_${CYCLE}_KSMF_${name}_05490${code}.pdf" "$DTPP/05490${code}.PDF"
done
curl -sSL -A "$UA" -o papers/FAA_Chart_Supplement_SW_eff2026-10-29_p262_KSMF.pdf \
  "https://aeronav.faa.gov/afd/29oct2026/sw_262_29OCT2026.pdf"

# --- excerpts cut from large PDFs (full PDFs go to a temp dir and are deleted) ---------------------------
# gs may print "pdfmark destination ..." or an openjpeg warning: harmless. The page lists are original PDF pages.
T=$(mktemp -d)
cut_pdf() { gs -q -dNOPAUSE -dBATCH -dSAFER -sDEVICE=pdfwrite -sPageList="$2" -sOutputFile="papers/$3" "$1"; }
curl -sSL -A "$UA" -o "$T/iph.pdf" "$IPH/FAA-H-8083-16B.pdf"
cut_pdf "$T/iph.pdf" 3,5,8,9,204-206,213 FAA-H-8083-16B_Instrument_Procedures_Handbook_2017_EXCERPT_simultaneous_approaches.pdf
curl -sSL -A "$UA" -o "$T/terps.pdf" "$ORD/Order_8260.3G.pdf"
cut_pdf "$T/terps.pdf" 1,374-391,457-463,477-481 FAA_Order_8260.3G_TERPS_eff2024-07-01_EXCERPT_ch15_AppE.pdf
curl -sSL -A "$UA" -o "$T/sfim.pdf" "$ORD/8200.1D_CHG_1_2_(Final).pdf"
cut_pdf "$T/sfim.pdf" 1-2,272-274,409-411 FAA_Order_8200.1D_Chg2_USSFIM_eff2024-09-20_EXCERPT_LOC_width.pdf
curl -sSL -A "$UA" -o "$T/o826019.pdf" "$ORD/Order_8260.19K.pdf"
cut_pdf "$T/o826019.pdf" 1,297-298 FAA_Order_8260.19K_Flight_Procedures_and_Airspace_eff2025-01-15_EXCERPT_8-6-12.pdf
curl -sSL -A "$UA" -o "$T/au_enr.pdf" "https://www.airservicesaustralia.com/aip/current/aip/enroute_03SEP2026.pdf"
cut_pdf "$T/au_enr.pdf" 1,161-162 AIP_Australia_ENR_eff2026-09-03_EXCERPT_ENR1.5_established.pdf
rm -rf "$T"
