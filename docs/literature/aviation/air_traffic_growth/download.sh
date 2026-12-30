#!/usr/bin/env bash
# Re-fetches the air-traffic growth sources into papers/ (PDFs are not tracked in git).
set -euo pipefail
dest="$(cd "$(dirname "$0")" && pwd)/papers"
mkdir -p "$dest"
get() { curl -fL --max-time 120 --retry 3 -o "$dest/$1" "$2"; }
get ACI_LAC_Global_Outlook_2010_ICAO_NGAP_Quito_2011.pdf "https://www.icao.int/sites/default/files/sp-files/SAM/Documents/2011/11CATC/4.%20NGAP%20ACI-LA%20Webster.pdf"
get ACI_World_Busiest_Airports_Final_2025_Release_2026-07-15.html "https://aci.aero/2026/07/15/worlds-busiest-airports-atlanta-holds-asia-climbs-strong-demand-while-asia-pacific-growth-reshape-the-rankings/"
get FAA_EUROCONTROL_US_Europe_Comparison_2017.pdf "https://www.faa.gov/air_traffic/publications/media/us_eu_comparison_2017.pdf"
get IATA_Chart_of_the_Week_US_ATC_Delays_2026-08-21.pdf "https://www.iata.org/en/iata-repository/publications/economic-reports/us-atc-caused-delays-outpaced-traffic-growth/"
