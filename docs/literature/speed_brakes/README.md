# Speed-brake (spoiler) drag and approach deceleration

Downloaded 2026-10-31. Read for how much drag a deployed speed brake adds (ΔC_D, ΔC_L, per type, against
deflection and speed), how fast it deploys, how configuration drag is modelled and scheduled in fast-time
models, and what deceleration crews plan for on approach.
PDFs are git-ignored (`*.pdf` in the repository `.gitignore`): `bash download.sh` fetches them again (it never
overwrites a file). Downloaded files are untrusted; they were read with `pdftotext` and page renders only.
The quoted passages with page numbers are in `excerpts/<bib key>.txt`.

| File | Document | bib key | Read for | sha256 |
|---|---|---|---|---|
| `Rosenow_2022_Aerospace_speed_brakes.pdf` | Rosenow, J.; Sachwitz, T.; Kamo, S.; Chen, G.; Fricke, H. Aircraft-Type-Specific Impact of Speed Brakes on Lift and Drag. *Aerospace* 2022, 9(5), 263. doi:10.3390/aerospace9050263 (CC BY 4.0). https://mdpi-res.com/d_attachment/aerospace/aerospace-09-00263/article_deploy/aerospace-09-00263.pdf | `rosenow2022speedbrakes` | Per-panel ΔC_L, ΔC_D model (Hanke 1971 NASA B747-100, Eqs. 13–14, p. 7) transferred to 12 types by equal effective area (Eq. 18, p. 9); panel tables for A310/A319/A320/A321/A330/A380/B737/B767/B777/CRJ900/E170/E190 (pp. 10–11); max ΔC_D, ΔC_L per type at M 0.82 / FL300 (Fig. 5, p. 12, plot only); earlier studies' numbers (pp. 2–3); the constant ΔC_D = 0.02 of Sáez & Prats 2020; one B748F validation flight (pp. 14–16) | `b707812d3d3815a8d11e35fc63a9a4a8ed54b054967dc4c99576ef462e19db09` |
| `MITRE_PR15-1318_point_mass_model.pdf` | Weitz, L. A. *Derivation of a Point-Mass Aircraft Model used for Fast-Time Simulation*. MITRE Technical Report MTR150184, PR 15-1318, April 2015. Original https://www.mitre.org/sites/default/files/publications/pr_15-1318-derivation-of-point-mass-aircraft-model-used-for-fast-time-simulation.pdf (HTTP 403 to scripts); fetched from the Wayback capture https://web.archive.org/web/20250716062237id_/ + that URL | `weitz2015mitre` | Speed brake = +60 % C_D at full deployment, first-order lag k = 0.10 s⁻¹ (p. 7, Table 1 p. 13); deployment logic, commanded fraction 0.5, never in LDG+GEAR (pp. 10–13); BADA 3.11 configuration drag CR/AP/LDG + gear ΔC_D0 and the speed schedule for configuration changes (pp. 20–21) | `0f6e8fdcfe4db9c753dec9f44f99bcf024ff57b245eedc5a2c6ecd66bc67efcf` |
| `NACA_TN1939_Stephenson_1949_aerodynamic_brakes.pdf` | Stephenson, J. D. *The Effects of Aerodynamic Brakes upon the Speed Characteristics of Airplanes*. NACA TN 1939, Ames Aeronautical Laboratory, September 1949. NTRS 19930082614. https://ntrs.nasa.gov/api/citations/19930082614/downloads/19930082614.pdf | `stephenson1949nacatn1939` | Table I (p. 20): ΔC_D on wing area and on brake area for 18 brake types (split flaps, spoilers, perforated plates, fuselage brakes), zero lift, M < 0.3; Fig. 7 (p. 31) ΔC_D vs percent deflection; Mach dependence (p. 15). Historical (1940s fighter/bomber wings), not transport flight spoilers. The server prepends a 436-byte header before `%PDF`; the hash is of the file as served | `02e8c759d03a84c00eb36dc68ac1089b4bb20cac42d283ed455d79e734698fe7` |
| `Airbus_FOBN_Aircraft_Energy_Management_during_Approach.pdf` | Airbus Customer Services. *Flight Operations Briefing Notes — Approach Techniques: Aircraft Energy Management during Approach*. FLT_OPS-APPR-SEQ03-REV02, October 2005. SKYbrary bookshelf 166: https://skybrary.aero/sites/default/files/bookshelf/166.pdf | `airbus2005fobnenergy` | Typical decelerations (p. 3): level flight 10–15 kt/nm approach flaps, 20–30 kt/nm gear down + flaps full; 3° glide path 10–20 kt/nm landing flaps + gear; clean on 3° usually not possible; speed brakes not recommended below 1000 ft AAL and/or in landing flaps (p. 4); 10 kt/nm planning rate, OM 160 kt example (p. 4) | `5f70c44cba8a1f2d203f671045339b0486745a94009bcb14efdcbd7b1ec216d8` |
| `FSF_ALAR_BN4.2_Energy_Management.pdf` | Flight Safety Foundation. *FSF ALAR Briefing Note 4.2 — Energy Management*. ALAR Tool Kit, 2009. SKYbrary bookshelf 857: https://skybrary.aero/sites/default/files/bookshelf/857.pdf | `fsf2009alarbn42` | The FSF wording of the same deceleration values (p. 2), which differs from the Airbus note in what the 20–30 and 10–20 kt/nm refer to ("during extension of" gear/flaps); speed brakes "not recommended or not permitted below 1,000 feet above airport elevation or with landing flaps extended" (p. 2) | `303baf4fff6341d3180213fa45cbe98e3c583a2f7a1989613b2486e7c8885d3a` |
| `Hanke_1970_B747_simulation_vol2_modeling_data.pdf` | Hanke, C. R.; Nordwall, D. R. *The Simulation of a Jumbo Jet Transport Aircraft. Volume II: Modeling Data*. Boeing D6-30643 Vol. II, September 1970, for NASA Ames. NASA CR-114494, NTRS 19730001300. https://ntrs.nasa.gov/api/citations/19730001300/downloads/19730001300.pdf (636 pp., 73 MB scan) | `hanke1970b747vol2` | The B747-100 spoiler data Rosenow et al. digitised: drag-increment formula (p. 3.0-2), ΔC_D of panels 6+7 at 20° by flap setting (printed table, p. 3.0-12), plots for panels 5/8 and groups 2-4/9-11 vs deflection and flaps (pp. 3.0-10, 3.0-11), Mach factor (p. 3.0-13); which panels are in-flight speed brakes (pp. 1.2, 9.2-2); surface rates 75 and 25 deg/s (p. 1.3-7) | `eced3f9affc2b81163ed7bf568b9b56099592392111078cde3262f9768e7e835` |
| `Sun_2020_OpenAP_Aerospace.pdf` | Sun, J.; Hoekstra, J. M.; Ellerbroek, J. OpenAP: An Open-Source Aircraft Performance Model for Air Transportation Studies and Simulations. *Aerospace* 2020, 7(8), 104. doi:10.3390/aerospace7080104 (CC BY 4.0). https://mdpi-res.com/d_attachment/aerospace/aerospace-07-00104/article_deploy/aerospace-07-00104.pdf | `sun2020openap` | OpenAP's non-clean drag: flap ΔC_D (Eq. 32, pp. 9–10), Oswald change (Eq. 33), gear ΔC_D (Eq. 35, p. 10), sum (Eq. 36, p. 11); A320 values C_D0 clean 0.018 / final approach 0.024, gear 0.017 (p. 21). No speed-brake model; no accuracy statement for non-clean drag; drag-polar comparison with BADA 3.12 is clean only (p. 15) | `f1ca2d3cd78f425ace5bcd82acabd6f9d2114d0ef9351cf99a4fabc246615cd2` |

Not stored as a file:

- `pybada2025speedbrakes` — EUROCONTROL, pyBADA, https://github.com/eurocontrol-bada/pybada, commit
  `3392198f42940e6fdf13008b3d543d592d4143e2`, `src/pyBADA/bada4.py` (`BADA4.CD`, lines 1620–1681) and
  `src/pyBADA/myTypes.py` (`SpeedBrakes`, lines 49–64), read as text: "simple speed brakes model",
  ΔC_D = 0.03 × deployment percent / 100; expedite descent also +0.03. This is EUROCONTROL's software, not the
  BADA 4 User Manual.

Not downloaded:

- `sun2020dragpolar` — Sun, J.; Hoekstra, J. M.; Ellerbroek, J. Estimating aircraft drag polar using open
  flight surveillance data and a stochastic total energy model. *Transportation Research Part C* 114 (2020)
  391–404. doi:10.1016/j.trc.2020.01.026. Tried: https://repository.tudelft.nl/file/File_fc242ad5-d745-4225-8f2b-ef7faf810d0a
  and https://repository.tudelft.nl/file/File_edf40bb0-1e9f-4d1b-99e5-6d15b4e32410 (connection timed out),
  https://research.tudelft.nl/files/71038050/published_OpenAP_drag_polar.pdf (HTTP 403, also with WebFetch),
  Wayback availability API (HTTP 429). The abstract (quoted in `excerpts/sun2020dragpolar.txt`) says only that
  flap and gear drag are added "by combining additional data from the literature"; it gives no error for
  non-clean drag and does not mention speed brakes.
- BADA 4 User Manual (EUROCONTROL) — licensed, not public; not looked for further. The public BADA 3.11 manual
  is what the MITRE report uses for configuration drag.

Cited inside the sources, not collected: Sáez, R.; Prats, X. (ICRAT 2020) — the constant ΔC_D = 0.02,
ΔC_L = 0 for full speed brakes, as quoted by Rosenow et al. p. 2; Hanke, C. (NASA, 1971) *The Simulation of a
Jumbo Jet Transport Aircraft — Volume I: Mathematical Model* — Rosenow et al.'s citation; the modeling data
they digitised are in Volume II above.
