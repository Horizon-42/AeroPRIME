# Airframe facts, batch 2 (2026-11-01): sources

Types: GLF4, GLF5, GLF3, G280, GALX, G150, GA5C, GA6C, ASTR, WW24, H25A, H25B, H25C, BE40.
Values: `airframe_facts_batch2_20261101.csv`. The rules for choosing values are those of
`airframe_facts_sources.md`, section "How each value was chosen". Excerpts are in `airframe_excerpts/<id>.txt`.
The first line of each excerpt names the local file and its sha256. Documents are under
`data/aircraft_performance/airframes/` (git-ignored). Tiers: 1 = TCDS, 2 = manufacturer document,
3 = ICAO EDB, 4 = Poll-Schumann (cross-check only). "secondary" = accepted only when two independent
credible secondary sources print the same value.

The FAA ACD 2024-10 has a row with MTOW, MALW and approach speed for every one of the 14 types:

| type | ACD model | MTOW lb | MALW lb | approach kt |
|---|---|---:|---:|---:|
| ASTR | IAI Astra 1125 | 23,500 | 20,700 | 120 |
| BE40 | Beechjet 400/T-1 (400XP) | 16,100 | 15,700 | 114 |
| G150 | Gulfstream G150 | 26,100 | 21,700 | 130 |
| G280 | Gulfstream G280 | 39,600 | 32,700 | 125 |
| GA5C | G7-G500 | 79,600 | 64,350 | 132 |
| GA6C | G7-G600 | 94,600 | 76,800 | 129 |
| GALX | Galaxy/G200 | 35,650 | 30,000 | 130 |
| GLF3 | Gulfstream III | 69,700 | 58,500 | 140 |
| GLF4 | Gulfstream IV/G400 | 73,200 | 66,000 | 144 |
| GLF5 | Gulfstream V | 90,500 | 75,300 | 136 |
| H25A | HS 125-1/2/3/400/600 | 25,000 | 22,046 | 125 |
| H25B | Hawker 800XP | 28,000 | 23,350 | 137 |
| H25C | HS 125-1000 | 31,100 | 25,000 | 132 |
| WW24 | IAI 1124 Westwind | 23,500 | 19,000 | 129 |

The CSV columns `mtow_kg`, `malw_kg` and `approach_speed_kt` are therefore empty.

## Sources

| id | tier | title | publisher | revision / date | URL | local path | bytes | sha256 | provided |
|---|---|---|---|---|---|---|---:|---|---|
| `easa_tcds_im_a_070_i13 (excerpt file easa_tcds_im_a_070_i13_b2)` | 1 (certification: EASA TCDS) | TCDS EASA.IM.A.070 - Gulfstream GII, GIII, GIV, GV | EASA | Issue 13, 06 August 2026 | https://www.easa.europa.eu/en/downloads/7384/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_IM_A_070_Gulfstream_GII-GV_Issue13.pdf` | 886,870 | `45e502417e6a30f8450e4f75a6d4341e19d857650db88861ce5d2edd8d4fbdce` | G-III engine, 11,400 lb take-off, weights (GLF3 variant); G-IV weights (GLF4 variant); GV engine, 65,611 N take-off, weights (GLF5 variant); no wing area. File of the earlier pack, re-hashed, unchanged |
| `easa_tcds_e_064_i2` | 1 (certification: EASA engine TCDS) | TCDS EASA.E.064 - Rolls-Royce Deutschland Spey 500 series engines | EASA | Issue 02, 10 July 2017 | https://www.easa.europa.eu/en/downloads/7695/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_E_064_Spey500_Issue2.pdf` | 461,013 | `72d013770596b679b4ada84873ce206a787259a5cf6eb1779315b7af400f8a71` | Spey 511-8 take-off 50.71 kN (merged cell, checked on the rendered page) - GLF3 thrust |
| `easa_tcds_e_018_i16` | 1 (certification: EASA engine TCDS) | TCDS EASA.E.018 - Rolls-Royce Deutschland BR700-710 series | EASA | Issue 16, 24 October 2023 | https://www.easa.europa.eu/en/downloads/7767/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_E_018_BR700-710_Issue16.pdf` | 432,846 | `b04134019cacd7e5098150bd5b87657289c81b9dc79bf6f317be55a8d5d8fd34` | BR700-710A1-10 take-off 65,6 kN - GLF5 thrust (earlier pack's file and excerpt, reused) |
| `easa_tcds_e_063_i6` | 1 (certification: EASA engine TCDS) | TCDS EASA.E.063 - Rolls-Royce Deutschland Tay series | EASA | Issue 06, 20 February 2024 | https://www.easa.europa.eu/en/downloads/7697/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_E_063_Tay_Issue06.pdf` | 415,639 | `ef463f5d29070d3a51a62c419e3eaac3055ab21a74457b838f92743d2f2a57b5` | Tay 611-8 61,61 kN - GLF4 thrust (earlier pack, re-checked) |
| `easa_tcds_im_a_228_i3` | 1 (certification: EASA TCDS) | TCDS EASA.IM.A.228 - Gulfstream G150 | EASA | Issue 03, 26 May 2025 | https://www.easa.europa.eu/en/downloads/7228/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_IM_A_228_G150_Issue3.pdf` | 326,917 | `2452ecca1d67c1b5dd9e8d5e214a71db07af113753b1624a376d24aff7c866e8` | G150 engine TFE 731-40AR-200G, MTOW/MLW, 'retaining the wings' of the G100; wingspan only |
| `easa_tcds_im_e_011_i8` | 1 (certification: EASA engine TCDS) | TCDS EASA.IM.E.011 - Honeywell TFE731-20, -40, -50, -60 series | EASA | Issue 08, 30 July 2026 | https://www.easa.europa.eu/en/downloads/7781/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_IM_E_011_TFE731-20-60_Issue08.pdf` | 461,817 | `72e2f61b95af3331f75e5cab5b8c534289e6b30a93975476f99b8107bfdc310d` | TFE731-40AR take-off 19.66 kN - G150 thrust (earlier pack's file and excerpt, reused) |
| `easa_tcds_im_e_051_i4` | 1 (certification: EASA engine TCDS) | TCDS EASA.IM.E.051 - Pratt & Whitney Canada PW305 & PW306 series | EASA | Issue 04, 17 November 2015 | https://www.easa.europa.eu/en/downloads/7711/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_IM_E_051_PW306_Issue04.pdf` | 133,038 | `f37e95baa670601a60cf6096424b27097756212c9c92549eadc44385968ec9d6` | PW305 / PW305B normal and 5-min take-off - H25C thrust; PW306A - GALX (earlier pack's file and excerpt, reused) |
| `easa_tcds_im_e_096_i7` | 1 (certification: EASA engine TCDS) | TCDS EASA.IM.E.096 - Pratt & Whitney Canada PW800 series | EASA | Issue 07, 08 October 2025 | https://www.easa.europa.eu/en/downloads/33453/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_IM_E_096_PW800_Issue07.pdf` | 454,828 | `dce5023ad9b13654f240678ddfb6d9ade9482e855bdfcd6551065822d16a9055` | PW814GA 6863 daN - GA5C thrust; PW815GA - GA6C (earlier pack's file and excerpt, reused) |
| `easa_tcds_im_a_595_i15 (excerpt file easa_tcds_im_a_595_i15_b2)` | 1 (certification: EASA TCDS) | TCDS EASA.IM.A.595 - Gulfstream GVII (G500, G600) | EASA | Issue 15, 28 November 2025 | https://www.easa.europa.eu/en/downloads/104086/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_IM_A_595_GVII_Issue15.pdf` | 531,050 | `87745d4c6251f4ac9b0301b689b1392c998e40ba6acea7aeb779dc0418fbe4a9` | GVII-G500 engine PW814GA, wingspan 26.30 m; no thrust, no wing area |
| `easa_tcds_im_a_013_i5 (excerpt file easa_tcds_im_a_013_i5_b2)` | 1 (certification: EASA TCDS) | TCDS EASA.IM.A.013 - Galaxy / Gulfstream 200 | EASA | Issue 05, 26 May 2025 | https://www.easa.europa.eu/en/downloads/7500/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_IM_A_013_G200_Issue05.pdf` | 363,643 | `6a13a864bd47bdf822dd0efabe12c857014e456e3ddd75d77b94912e3902e2f6` | Gulfstream 200 = Galaxy except designation; MTOW 35650 lbs with MOD G2-10082 (GALX wing-area transfer) |
| `easa_tcds_im_a_348_i6` | 1 (certification: EASA TCDS) | TCDS EASA.IM.A.348 - Gulfstream G280 | EASA | Issue 06, 26 May 2025 | https://www.easa.europa.eu/en/downloads/7184/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_IM_A_348_G280_Issue6.pdf` | 319,095 | `6f278d7f6fd8bb535715607388e838e1b508706937caef2c285515f915ea826a` | G280 normal take-off 33.03 kN (earlier pack, re-checked) |
| `easa_tcds_im_e_077_i1` | 1 (certification: EASA engine TCDS) | TCDS EASA.IM.E.077 - Pratt & Whitney Canada JT15D series | EASA | Issue 01, 07 September 2006 | https://www.easa.europa.eu/en/downloads/7671/en | `data/aircraft_performance/airframes/easa/EASA_TCDS_IM_E_077_JT15D_Issue01.pdf` | 288,270 | `a0697a5ff155098b86c72c84cecf080a9c3a6eabad3de05879df857287a46684` | JT15D-5/-5R 1319 daN - BE40 thrust (earlier pack, re-checked) |
| `faa_tcds_a16nm_r9` | 1 (certification: FAA TCDS) | TCDS A16NM - Gulfstream 1125 Westwind Astra, Astra SPX, Gulfstream 100, Gulfstream G150 | FAA | Revision 9, October 26, 2022 | https://drs.faa.gov/browse/excelExternalWindow/DRSDOCID185926348620221028150119.0001 | `data/aircraft_performance/airframes/faa/FAA_TCDS_A16NM_Rev9.pdf` | 477,328 | `8bef8ee3082433ab22bc01f033dbe87e1246fdbf10fd4c12b63ae61e369ef07d` | Astra 1125 engines, 3,700 lb take-off, weights (ASTR); SPX wing modified; G100 = SPX; G150 changes, 4420 lb, APR note, weights |
| `faa_tcds_a2sw_r13` | 1 (certification: FAA TCDS) | TCDS A2SW - Israel Aircraft Industries 1121, 1121A, 1121B, 1123, 1124, 1124A | FAA | Revision 13, April 17, 1980 | https://drs.faa.gov/browse/excelExternalWindow/AD46ABF7E926A72F8525672700701087.0001 | `data/aircraft_performance/airframes/faa/FAA_TCDS_A2SW_Rev13.pdf` | 587,715 | `86911b77924b398998d77676b32fea64eac0ea6ae995664cee65fba68fae5b02` | Model 1124 / 1124A engines TFE-731-3-1G, 3,700 lb take-off, MTOW 23,500 / MLW 19,000 lb (WW24) |
| `faa_tcds_e6we_r18` | 1 (certification: FAA engine TCDS) | TCDS E6WE - Honeywell TFE731-2 ... -5R series | FAA | Revision 18, March 27, 2026 | https://drs.faa.gov/browse/excelExternalWindow/DRSDOCID176321561520260605175830.0001 | `data/aircraft_performance/airframes/faa/FAA_TCDS_E6WE_Rev18.pdf` | 183,931 | `8d00e9b7cb799d9e1f1f2079dcf41444de316c4f72f80c139f82869e98e97599` | TFE731-3/-3A take-off 3700 lb (ASTR, WW24); -5BR 4750 lb (H25B) (earlier pack's file and excerpt, reused) |
| `faa_tcds_e1nm_r13` | 1 (certification: FAA engine TCDS) | TCDS E1NM - Honeywell TFE731-20, -40, -50, -60 series | FAA | Revision 13, March 27, 2026 | https://drs.faa.gov/browse/excelExternalWindow/DRSDOCID142173243720260605173736.0001 | `data/aircraft_performance/airframes/faa/FAA_TCDS_E1NM_Rev13.pdf` | 230,490 | `78ae356ebd4576f5a993967e4126bb81ead7c0536ec273507d61189bb022918d` | TFE731-40AR take-off 4420 lb, max continuous 4250 lb; -40R incorporates APR (G150 cross-check) |
| `faa_tcds_a3eu_r44` | 1 (certification: FAA TCDS) | TCDS A3EU - Hawker / BAe 125 series | FAA | Revision 44 | https://drs.faa.gov/browse/excelExternalWindow/5871EF1C07FE2CFC862581D300724B70.0001 | `data/reference_speeds/faa/FAA_TCDS_A3EU_Rev44.pdf` | 760,759 | `b771840f4c82b7d83a1ca8c836666a50b46b7c63ab48242c3f9090e46a670dae` | Series 600 Viper 601-22 3,675 lb and weights (H25A); Series 1000 PW305/PW305B thrust and weights (H25C); no wing area. File of the reference-speeds pack, re-hashed |
| `faa_tcds_a16sw_r29` | 1 (certification: FAA TCDS) | TCDS A16SW - Textron Aviation MU-300-10, 400, 400A, 400T | FAA | Revision 29, October 12, 2016 | https://drs.faa.gov/browse/excelExternalWindow/231916F7717E56DC8625811A00650FEA.0001 | `data/aircraft_performance/airframes/faa/FAA_TCDS_A16SW_Rev29.pdf` | 325,827 | `a881e3f785b1881b69f11ba5ba19f9bbec7c48f8152c387a76deaa5e63b1c2f3` | 400A take-off thrust and MTOW (BE40, earlier pack, re-checked) |
| `faa_acd_2024_10` | FAA database (variant key; the brief's reference) | FAA Aircraft Characteristics Database | FAA | October 2024 spreadsheet | (file of the reference-speeds pack) | `data/reference_speeds/faa/FAA-Aircraft-Characteristics-Database-2024-10.xlsx` | 125,570 | `3e68848b6bb99f9700e25d33c080b993a80dc962d581a391f89aee94b6c8fcb3` | Model_FAA, MTOW_lb, MALW_lb, Approach_Speed_knot for all 14 types (read with the Python standard library; openpyxl is not installed in env aeroviz) |
| `gulfstream_g500_page` | 2 (manufacturer document) | G500 product page | Gulfstream Aerospace | HTML as served 2026-09-23 | https://www.gulfstream.com/en/aircraft/gulfstream-g500/ | `data/reference_speeds/gulfstream/gulfstream_g500.html` | 122,625 | `511b4a86108d8b980395fc6c6a68eaf9fdbd4a105f385867f530afe4c0e95715` | PW814GA 'Rated Takeoff Thrust (each)' 67.36 kN / 15,144 lb (contradicts the engine TCDS). File of the reference-speeds pack |
| `gulfstream_g150_specs_2005` | 2 (manufacturer document) | G150 specification sheet (g150_spec_sht_2005.pdf) | Gulfstream Aerospace | 2005 sheet, Wayback capture 2006-02-10 | https://web.archive.org/web/20060210120608id_/http://gulfstream.com:80/_forms/_brochures/g150_spec_sht_2005.pdf | `data/aircraft_performance/airframes/gulfstream/wayback_20060210120608_g150_spec_sht_2005.pdf` | 4,644,487 | `931a276f846dd0b54eca71fee8416cffe6d8c034b835fd002d789d6960f9910d` | Rated Takeoff Thrust (each) 4,420 lb / 19.66 kN, MTOW 26,100 lb (G150 corroboration); no wing area |
| `galaxy_aerospace_galaxy_specs_2001` | 2 (manufacturer document, archived) | Galaxy Business Jet - Specifications | Galaxy Aerospace Corporation | web page, Wayback capture 2001-03-01 | https://web.archive.org/web/20010301043053id_/http://galaxyaerospace.com:80/galaxy/specifications.html | `data/aircraft_performance/airframes/galaxy_aerospace/wayback_20010301043053_galaxy_specifications.html` | 20,617 | `358084b1e35ad0f3fbd6ab38ef909301ac961956ed3272589cfbe029bab3c889` | Galaxy wing area 369.0 sq ft / 34.28 m - GALX wing area |
| `galaxy_aerospace_galaxy_specs_1999` | 2 (manufacturer document, archived) | About Galaxy Aerospace - Galaxy Specifications | Galaxy Aerospace Corporation | web page, Wayback capture 1999-10-23 | https://web.archive.org/web/19991023092056id_/http://www.galaxyaerospace.com:80/galaxy_specs.html | `data/aircraft_performance/airframes/galaxy_aerospace/wayback_19991023092056_galaxy_specs.html` | 9,266 | `f504b24001adde3c57819629df79b31312fafee9fe02da2041540d927b59333d` | same: Area 369.0 sqft / 34.28 sqm (corroboration) |
| `galaxy_aerospace_spx_specs_2001` | 2 (manufacturer document, archived) | SPX Business Jet - Specifications (Astra SPX) | Galaxy Aerospace Corporation | web page, Wayback capture 2001-04-17 | https://web.archive.org/web/20010417182855id_/http://galaxyaerospace.com:80/spx/specifications.html | `data/aircraft_performance/airframes/galaxy_aerospace/wayback_20010417182855_spx_specifications.html` | 19,966 | `366c79e80189ea9f0429a4eeb4ee84a39856aca10881bf4cf3640b46c7c4069f` | Astra SPX wing area 316.6 sq ft / 29.41 sq m - G150 wing area (via IM.A.228 and A16NM) |
| `galaxy_aerospace_spx_specs_1999` | 2 (manufacturer document, archived) | The SPX Business Jet - Specifications | Galaxy Aerospace Corporation | web page, Wayback capture 1999-10-22 | https://web.archive.org/web/19991022224058id_/http://www.galaxyaerospace.com:80/astra_specs.html | `data/aircraft_performance/airframes/galaxy_aerospace/wayback_19991022224058_astra_specs.html` | 9,162 | `43e4d51440a49bef33ed3916fab2988fcf63db2807a2787bc2a4294c8ab07663` | same, Area 316.6 sq ft / 29.42 sq m (rounding differs) |
| `donald_ewa_1997` | secondary (reference book) | The Encyclopedia of World Aircraft, gen. ed. David Donald, ISBN 1-8941-0224-X | Aerospace Publishing / Orbis Publishing (Prospero Books) | Copyright 1997, reprinted 1998; Internet Archive user upload of 2026-09-21 | https://archive.org/download/the-encyclopedia-of-world-aircraft_202609/The%20encyclopedia%20of%20world%20aircraft_djvu.txt | `data/aircraft_performance/airframes/books/encyclopedia_of_world_aircraft_djvu.txt` | 6,723,237 | `a1b1a601a28c483aac9e2cd042a5765db3356e8da443a5b2d30ea1e83765dd5f` | Beechjet 400A wing area 22.43 m2 (241.4 sq ft) - BE40 (page image n108 kept: data/aircraft_performance/airframes/books/encyclopedia_of_world_aircraft_n108.jpg); BAe 1000 34.75 m2 (H25C candidate; page image n210 kept). The 174 MB PDF was not kept |
| `aopa_pilot_1992_beechjet400a` | secondary (aviation magazine pilot report) | Beechjet 400A - Fast and with a Star Wars panel (Specifications box) | AOPA Pilot (Aircraft Owners and Pilots Association) | March 5, 1992; web page as served 2026-11-01 | https://www.aopa.org/news-and-media/all-news/1992/march/pilot/beechjet-400a | `data/aircraft_performance/airframes/aopa/aopa_pilot_1992-03_beechjet-400a.html` | 152,026 | `ff355578fc2927069851092a9c86010d8cc8c6779116f33904e106f6a90592f8` | Beechjet 400A wing area 241.4 sq ft, MTOW 16,100 lb - BE40 second source |
| `hanai_1985_jjsass_mu300` | secondary (peer-reviewed journal; author at Mitsubishi Heavy Industries) | Hanai T., MU-300 no Deep Stall tokusei (Deep stall characteristics of the MU-300), J. JSASS 33(377) 322-325, DOI 10.2322/jjsass1969.33.322 | Japan Society for Aeronautical and Space Sciences (J-STAGE) | June 1985 | https://www.jstage.jst.go.jp/article/jjsass1969/33/377/33_377_322/_pdf/-char/ja | `data/aircraft_performance/airframes/jsass/Hanai_1985_MU-300_DeepStall_JJSASS33-377.pdf` | 2,842,223 | `507f2fa9b169bc14cda3ce9009caa5aedec7e53121a3ce8aa14dd3bdd54f4e47` | MU-300 wing area 22.43 m2 (read from the rendered page; crop kept as data/aircraft_performance/airframes/jsass/Hanai_1985_MU-300_p2_spec_table_render250dpi.png) - BE40 supporting source |
| `donald_mcag_1999` | secondary (reference book; candidate, not used) | The Modern Civil Aircraft Guide, ed. David Donald | Chartwell Books / Aerospace Publishing | 1999; Internet Archive item the-modern-civil-aircraft-guide-from-the-1950s-to-the-present-day_202610 | https://archive.org/download/the-modern-civil-aircraft-guide-from-the-1950s-to-the-present-day_202610/page/n79_w1600.jpg | `data/aircraft_performance/airframes/books/modern_civil_aircraft_guide_n79.jpg` | 201,963 | `281df2d95c78490861606affd6657b6f6e8976167418c9d6487d8b3b89bcaa35` | BAe 125-800 wing area 34.74 m2 (374 sq ft) - H25B candidate (one lineage only) |
| `nasa_ntrs_20140008316` | secondary (NASA/AIAA conference paper; candidate, not used) | An Overview of NASA's SubsoniC Research Aircraft Testbed (SCRAT), Baumann, Hernandez, Ruhf | NASA Dryden Flight Research Center / AIAA | AIAA Atmospheric Flight Mechanics Conference, 19 August 2013 (NTRS 20140008316) | https://ntrs.nasa.gov/api/citations/20140008316/downloads/20140008316.pdf | `data/aircraft_performance/airframes/nasa/NASA_NTRS_20140008316.pdf` | 1,884,726 | `97afd216f779a51583c3533c2efafd42ae81844fcdee416223b552dc21fec457` | Gulfstream III wing area 934.6 ft2, MTOW 69,700 lb (GLF3 candidate) |
| `nasa_ntrs_20160007775` | secondary (NASA/AIAA conference paper; candidate, not used) | Aerodynamic Flight-Test Results for the Adaptive Compliant Trailing Edge, Cumming et al. | NASA Armstrong Flight Research Center / AIAA | AIAA Aviation 2016, 13 June 2016 (NTRS 20160007775) | https://ntrs.nasa.gov/api/citations/20160007775/downloads/20160007775.pdf | `data/aircraft_performance/airframes/nasa/NASA_NTRS_20160007775.pdf` | 3,304,798 | `60dbf616e9677d81b011b3e49a2b88fd37b2e8c8e9033f32e4793c869751c48c` | GIII wing area 934.6 ft2; cites the SCRAT overview (its ref. 2), so not independent |
| `nasa_ntrs_20080018649` | secondary (NASA/AIAA conference paper with a Gulfstream co-author; candidate, not used) | Preliminary Analysis of Acoustic Measurements from the NASA-Gulfstream Airframe Noise Flight Test, Khorrami, Lockard, Humphreys, Choudhari, Van de Ven, AIAA 2008-2814 | NASA Langley Research Center / Gulfstream / AIAA | 2008 (NTRS 20080018649) | https://ntrs.nasa.gov/api/citations/20080018649/downloads/20080018649.pdf | `data/aircraft_performance/airframes/nasa/NASA_NTRS_20080018649.pdf` | 1,890,482 | `e8eb74bd9edd576383cfcba8dfff3928f619f635500d0b89c3b4c76cf2a6c820` | G550 gross wing area 1137 sq ft / 105.63 sq m (GLF5 candidate; G550, not GV) |
| `ps_params_20250328` | 4 (peer-reviewed data set, cross-check only) | Poll-Schumann aircraft parameter file ps-aircraft-params-20250328.csv (pycontrails) | pycontrails | file dated 2025-03-28 | https://github.com/contrailcirrus/pycontrails | `data/aircraft_performance/pycontrails/x/pycontrails/models/ps_model/static/ps-aircraft-params-20250328.csv` | 26,185 | `2d462e5a8cc4f1fbf8671b8f850232562d0acf86981b24633dc1f96d2978a0db` | GLF5 (Type G-550) Sref_m2 105.56 (cross-check; earlier pack's file and excerpt) |

## Not found

Wing area. Each search below was run, and none found a tier-1/2 document or two independent secondary sources.

- **GLF3**:
  - The NASA SCRAT overview (`nasa_ntrs_20140008316`) prints 934.6 ft2 (86.83 m2).
  - The NASA ACTE paper (`nasa_ntrs_20160007775`) prints the same value, but its ref. 2 is the SCRAT overview. One lineage only.
  - Jane's 1979-80 to 1985-86 and the Observer's books print 86.83 m2 (934.6 sq ft). These are Internet Archive full-text snippets of loan-only volumes, so they are pointers only.
  - FAA A12EA Rev 54 was searched (downloaded, not kept) and has no wing area. EASA IM.A.070 has none either.
- **GLF4**: no open document found. Jane's 1986-87 and the Observer's books print 88.29 m2 (950.39 sq ft) as snippets only.
- **GLF5**: the only open document is `nasa_ntrs_20080018649`, and it gives the **G550** (1137 sq ft / 105.63 sq m), not the GV. No document found says that the GV and the G550 wings are equal.
- **G280**: none. EASA IM.A.348 gives the span only. The Gulfstream G280 page and the archived G280SpecSheet.pdf (2016) give no area.
- **GA5C, GA6C**: none. EASA IM.A.595 gives the span only (26.30 m for the G500). The Gulfstream product pages and spec sheets give span and thrust only.
- **ASTR** (basic 1125):
  - The Astra SPX pages print 316.6 sq ft.
  - FAA A16NM says the SPX has "installation of winglets and minor structural modifications to the wing", so the SPX value was not carried over to the 1125.
  - Jane's 1986-87 and 1987-88 print 29.40 m2 (316.6 sq ft) as snippets only.
- **WW24**: no open document. Jane's and Observer's print 28.64 m2 (308.26 sq ft) as snippets only.
- **H25A** (Series 600): no open document names the Series 600.
  - The search reported NASA TM X-56037 (1976), with the HS 125-400 at 32.8 m2. Its table is a rotated scan with no usable text layer. The file was downloaded and deleted.
  - The search also reported books with Series 1 values. Neither is used.
- **H25B**:
  - `donald_mcag_1999` prints BAe 125-800: 34.74 m2 (374 sq ft). That is the 125-800, not the 800XP.
  - The same publisher's encyclopedias print 34.75 m2, so the two are not independent.
  - Jane's snippets print 34.75 m2 (374 sq ft) and are loan-only.
  - The archived raytheonaircraft.com 800XP spec PDFs and Aviation Week (1996) give wing loading only.
- **H25C**: one open source only, `donald_ewa_1997` (BAe 1000, 34.75 m2 (374.0 sq ft), page image n210 checked).
- Other places searched without result:
  - Gulfstream spec sheets 2003-2010 on Wayback.
  - The Raytheon / Hawker Beechcraft archived spec PDFs.
  - NCAR HIAPER, NOAA G-IV and DLR HALO pages.
  - NTSB reports.
  - EASA IM.A.002 (cancelled) and EASA E.236 (Viper; no file on the page).
  - Jane's volumes on the Internet Archive (loan-only; search-inside answers 403).
  - Google Books (quota exceeded).

Thrust: found for every type.
- H25A: no engine TCDS for the Viper 601-22 could be downloaded (EASA E.236 has no file). The value is the aircraft TCDS A3EU Series 600 rating.

## Contradictions

| item | value used | other value | note |
|---|---|---|---|
| GA5C PW814GA take-off thrust | 68.63 kN (6863 daN, IM.E.096) | 67.36 kN / 15,144 lb (Gulfstream G500 page) | the engine TCDS is used, by the rule |
| GA6C PW815GA take-off thrust | 71.22 kN (7122 daN, IM.E.096) | 69.74 kN / 15,680 lb (Gulfstream G600 page, `gulfstream_g600_specs`) | as in the earlier pack |
| G150 TFE731-40AR | 19.66 kN (IM.E.011) | FAA A16NM and E1NM: take-off 4420 lb, max continuous 4250 lb; E1NM prints no separate normal take-off below the APR value | 4420 lb = 19.66 kN; the Gulfstream 2005 sheet also prints 4,420 lb / 19.66 kN |
| Astra SPX wing area (G150 value) | 29.41 m2 (2001 page) | 29.42 m2 (1999 page), both from 316.6 sq ft | rounding only; 316.6 ft2 = 29.413 m2 |
| GALX MTOW | ACD 35,650 lb (= EASA IM.A.013 with MOD G2-10082) | Galaxy page 34,850 lb; EASA basic 35,450 lb (MOD 7166) | the wing area is taken as unchanged by the weight MODs (no wing change is stated) |
| GLF5 wing area (not used) | empty | NASA 105.63 m2 (G550) vs Poll-Schumann `GLF5` (G-550) 105.56 m2 | both for the G550, not the GV |
| H25B / H25C wing area (not used) | empty | 34.74 m2 (Modern Civil Aircraft Guide, 125-800) vs 34.75 m2 (Encyclopedia, BAe 1000; Jane's snippets 125-800) | same publisher family |
| H25A MALW | (ACD only, not in the CSV) | ACD 22,046 lb vs A3EU 22,000 lb | 22,046 lb = 10,000 kg |
| GLF4 ACD weights | (ACD only) | ACD MTOW 73,200 lb is the basic G-IV, but ACD MALW 66,000 lb is the GIV-SP value | the variant is chosen by MTOW (G-IV, Tay 611-8), as in the earlier pack |
