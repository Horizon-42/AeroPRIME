# "Established on the final approach course" in numbers, and parallel runways 4,300 ft apart or more (read 2026-11-02)

Why: two questions about the separation judge.
- **Q1.** The judge (`data_pipe/traffic_windows/established.py`, design D92) calls an aircraft
  established only inside the FAF and the LPV cone, and with its track within 20° of the runway course.
  7110.65BB 5-9-6 b1 applies the dependent diagonal minimum "only after aircraft are established on the
  parallel final approach course". What does primary text give as a numeric definition or tolerance of
  "established" on a final approach course or localizer?
- **Q2.** `inference/runway_schedule.py` `FAA_PARALLEL_REGIMES` treats ≥ 4,300 ft (1,310.6 m) as independent,
  2,500–3,600 ft (762–1,097.3 m) as dependent 1.0 NM, 3,600–4,300 ft (1,097.3–1,310.6 m) as dependent 1.5 NM.
  What are the text's conditions for independent approaches by spacing, and is KSMF (17L/17R, 35L/35R)
  authorized for them?

How to read it (the README conventions):
- Every quote is copied from a file saved in `papers/` or in `../runway_assignment/official/`. "…" marks a cut.
  Paragraph numbers use ASCII hyphens.
- "PDF p." is the page of the **full original PDF**. For an excerpt in `papers/`, README §9 lists which
  original pages it holds. "printed" is the page number printed on that page.
- **Kind** says whom the text binds: **ATC rule** (an order for controllers or facilities), **pilot rule**
  (a requirement on pilots), **design rule** (procedure design / flight inspection), **guidance**
  (handbook, information appendix, manual), **test standard** (airman certification).
- "(reading)" marks a step the text does not state. "(arithmetic)" marks a number computed here.
- This note quotes and does not choose a design.

Sources and editions (provenance in README §9):

| short name | document | edition read |
|---|---|---|
| 7110.65BB | FAA Order JO 7110.65BB *Air Traffic Control* | Change 3, effective 7/9/2026 (HTML index "Effective: 7/9/2026 Change: Change 3"); letters and pages from the consolidated PDF in `../runway_assignment/official/` |
| 7210.3EE | FAA Order JO 7210.3EE *Facility Operation and Administration* | Change 3, effective 7/9/2026 |
| AIM | *Aeronautical Information Manual* | Change 3, effective 7/9/2026 (HTML index); letters and pages from the consolidated PDF in `../runway_assignment/official/` |
| P/CG | Pilot/Controller Glossary | Change 3, 7/9/2026 |
| IPH | FAA-H-8083-16B *Instrument Procedures Handbook* | 2017 (the FAA page offers no later edition on 2026-11-02) |
| TERPS | FAA Order 8260.3G *United States Standard for Terminal Instrument Procedures* | effective 07/01/2024; status "Active" on the FAA orders page |
| 8260.19K | FAA Order 8260.19K *Flight Procedures and Airspace* | effective 01/15/2025; "Active" |
| USSFIM | FAA Order 8200.1D *United States Standard Flight Inspection Manual*, with Changes 1 and 2 | Change 2 effective 09/20/2024; the page read is dated 04/15/2015 |
| ACS-8C / ACS-11A | FAA-S-ACS-8C *Instrument Rating – Airplane*; FAA-S-ACS-11A *ATP and Type Rating – Airplane* | both "November 2023" on the cover |
| AIP Australia | Airservices Australia, AIP Book, ENR | book dated 03 SEP 2026; the ENR 1.5 page read is dated 20 MAR 2025 |
| SOIR | ICAO Doc 9643 *Manual on Simultaneous Operations on Parallel or Near-Parallel Instrument Runways* | First Edition, 2004 (`../runway_assignment/official/`; file misnamed "2nd ed 2020", README §5 item 13) |
| d-TPP | FAA Terminal Procedures, KSMF approach plates | cycle 2611, valid 0901Z 2026-10-29 to 0901Z 2026-11-26 |
| Chart Supplement | FAA Chart Supplement Southwest, page 262 (KSMF) | 29 OCT 2026 to 24 DEC 2026 |

---

## Q1. What "established on the final approach course" means, in numbers

### Q1.1 The FAA's general definition, and where the word is used without one

| source | kind | exact quote |
|---|---|---|
| P/CG ESTABLISHED | definition (ATC and pilots) | "To be stable or fixed at an altitude or on a course, route, route segment, heading, instrument approach or departure procedure, etc." |
| P/CG NORMAL OPERATING ZONE (NOZ) | definition | "The NOZ is the operating zone within which aircraft flight remains during normal independent simultaneous parallel ILS approaches." |
| P/CG NO TRANSGRESSION ZONE (NTZ) | definition | "The NTZ is a 2,000 foot wide zone, located equidistant between parallel runway or SOIA final approach courses, in which flight is normally not allowed." |
| 7110.65BB 5-9-6 b1 (PDF p. 363, printed 5-9-9) | ATC rule | "Apply this separation standard only after aircraft are established on the parallel final approach course." |
| 7110.65BB 5-9-6 a1 | ATC rule | "Provide a minimum of 1,000 feet vertical or a minimum of 3 miles radar separation between aircraft during turn on." |
| 7110.65BB 5-9-7 a1 (PDF p. 363) | ATC rule | "Provide a minimum of 1,000 feet vertical or a minimum of 3 miles radar separation between aircraft : (a) during turn‐on to parallel final approach, or (b) until aircraft are established on a published segment of an approach authorized for Established on RNP (EoR) operations." |
| 7110.65BB 5-9-7 a1(b) NOTE | ATC rule (EoR only) | "Aircraft are considered EoR on an initial or intermediate segment … after the approach clearance has been issued, read back by the pilot and the aircraft is observed on the published procedure (lateral and vertical path, and within any procedure specified speed restriction)…" |
| 7110.65BB 5-9-7 d4 (PDF p. 365, printed 5-9-11) | ATC rule | "Clear the aircraft to descend to the appropriate glideslope/glidepath intercept altitude soon enough to provide a period of level flight to dissipate excess speed. Provide at least 1 mile of straight flight prior to the final approach course intercept." |
| 7110.65BB 5-9-7 e2 | ATC rule (final monitor) | "Instruct the aircraft to return to the correct final approach course when aircraft are observed to overshoot the turn‐on or to continue on a track which will penetrate the NTZ." |
| 7110.65BB 5-9-7 d6 NOTE 2 | ATC rule | "The aircraft is considered the center of the primary radar return for that aircraft, or, if an FMA or other color final monitor aid is used, the center of the digitized target of that aircraft, for the purposes of ensuring an aircraft does not penetrate the NTZ." |
| 7110.65BB 5-9-7 b3 NOTE 2 (also d5 NOTE) | ATC rule | "Where RCLS is ≤3400 feet, the normal operating zone (NOZ) is constant at 700 feet; and for RCLS ≥3400 feet, the no transgression zone (NTZ) remains constant at 2000 feet." |
| AIM 5-4-7 f NOTE 2 (PDF p. 424, printed 5-4-32) | pilot guidance | "An aircraft is not established on an approach while below published approach altitudes." |
| AIM 5-4-15 b1 (PDF p. 437, printed 5-4-45) | pilot information on ATC practice | "During turn on to parallel final approach, aircraft are normally provided 3 miles radar separation or a minimum of 1,000 feet vertical separation. The assigned altitude must be maintained until intercepting the glidepath, unless cleared otherwise by ATC. Aircraft will not be vectored to intercept the final approach course at an angle greater than thirty degrees." |
| AIM 5-4-13 c (PDF p. 433) | pilot rule | "Once cleared for an approach procedure, each pilot must maintain the lateral and vertical path of the procedure unless otherwise instructed by ATC." |

Already in README §8 and not repeated here: 4-8-1 b NOTE 3 (not established below a published segment
altitude), 5-9-2 a and TBL 5-9-1 (maximum **interception** angles 20° / 30°), 5-9-2 c (established as a pilot
report), FIG 5-9-1 Example 4 (established 8 NM out, beyond the approach segments), 5-5-4 j.

A word search of the full 7110.65BB, 7210.3EE, AIM, IPH and TERPS PDFs (and the USSFIM and 8260.19K) for
"deflection", "half-scale", "half full" and "full-scale" finds **no** use of a course-deviation tolerance for
"established". In the AIM, "full scale" occurs only in the
localizer course width (1-1-9 b2, Q1.3) and in GPS CDI sensitivity (1-1-17).

### Q1.2 The one numeric FAA definition: RNAV and RNP only

| source | kind | exact quote |
|---|---|---|
| **AIM 5-5-16 a11** (PDF p. 470, printed 5-5-10; *RNAV and RNP Operations*, a. Pilot) | pilot guidance | "Definition of “established” for RNAV and RNP operations. An aircraft is considered to be established on-course during RNAV and RNP operations anytime it is within 1 times the required accuracy for the segment being flown. For example, while operating on a Q-Route (RNAV 2), the aircraft is considered to be established on-course when it is within 2 NM of the course centerline." |
| AIM 5-5-16 a11 NOTE 1 | pilot guidance | "…confirm that the aircraft's lateral deviation display (or map display if being used as an allowed alternate means) is suitable for the accuracy of the segment being flown." |
| AIM 1-1-18 (WAAS) | pilot information | "…on long final approach segments, the initial scaling will be ±0.3 NM to achieve equivalent performance to GPS…" / "The width of the final approach course is tailored so that the total width is usually 700 feet at the runway threshold." |

The definition is lateral only. It does not name the final approach segment's accuracy value; the AIM text read
gives the final scaling as ±0.3 NM (555.6 m) for GPS/WAAS, then angular like an ILS close in.

### Q1.3 Localizer course width (what "full scale" is in metres)

| source | kind | exact quote |
|---|---|---|
| **AIM 1-1-9 b2** (PDF p. 78, printed 1-1-11) | pilot information | "The localizer signal is transmitted at the far end of the runway. It is adjusted for a course width of (full scale fly-left to a full scale fly-right) of 700 feet at the runway threshold." |
| **USSFIM 15.4.f(3)** (PDF p. 273, printed 15-35) | design rule (flight inspection) | "Localizers, offset localizers, and LDA(s) must be tailored to a course sector width not greater than 6° and a linear sector width of 700 ft at the following points: … (c) Point T for facilities supporting all other applications." |
| USSFIM 15.4.f(3), continued (PDF p. 274, printed 15-36) | design rule | "If the course sector width on a facility which supports a precision approach will not provide for at least 400 ft linear width at the runway threshold, the course must be restricted as unusable inside the point where the linear width is 400 ft." / "Some facilities with course widths less than 3.00° have had problems associated with aircraft overshooting turns to the approach course…" |
| USSFIM App. A, *ILS—Localizer Course Sector Width* (PDF p. 410, printed A-18) | definition | "The sum of the angular distances either side of the center of the course required to achieve full scale (150 µA) crosspointer deflection." |
| USSFIM App. A, *ILS—Half Course Sector* (PDF p. 409, printed A-17) | definition | "The sector, in a horizontal plane containing the course line and limited by the loci of points nearest the course line at which 75 µA occurs." |
| USSFIM App. A, *ILS Point "T."* (PDF p. 411, printed A-19) | definition | "A point at specified height located vertically above the intersection of the runway centerline and the runway threshold through which the downward extended straight line portion of the ILS glidepath passes." |
| TERPS App. E §6 ¶2a Note (PDF p. 481, printed E-25; information only, App. E §1 ¶1) | guidance | "The course width is the angular course deviation required to produce a full scale (+/-) course deviation indication of the airborne navigation instrument. This width is normally tailored to a parameter of not greater than +/- 3 degrees. For precision runways longer than 4000 feet, a linear sector width parameter of +/-350 feet each side of centerline at RWT applies." Formula E-1: "𝜃W = arctan(350 / D)", "D = Distance from LOC antenna to RWT (in feet)" |

So "half-scale" on a localizer is, by these definitions, the 75 µA line: ±175 ft (53.3 m) at the threshold for a
tailored localizer, widening with distance from the antenna.

(arithmetic) For a localizer antenna about 1,000 ft beyond the stop end of an 8,605 ft runway (KSMF 17L length
from the Chart Supplement; the 1,000 ft antenna offset is an assumption, not a source value), D ≈ 2,928 m,
θW = arctan(350 ft / D) ≈ 2.09°. Half-scale (half of θW) each side of the course is then about 144 m at 5 km,
236 m at 10 km, 418 m at 20 km and 509 m at 25 km from the threshold. The ICAO-style half-scale test below would
therefore accept larger cross-track errors far out than near the runway.

### Q1.4 A numeric "established" in another state's AIP (the ICAO wording)

| source | kind | exact quote |
|---|---|---|
| **AIP Australia ENR 1.5 para 1.22.2 Note** (book 03 SEP 2026; page ENR 1.5-21 dated 20 MAR 2025; full-PDF p. 161) | pilot rule (Australia), in a paragraph on descent in approach procedures | "Note: “Established” means being within half full scale deflection for the ILS, VOR and GNSS, within ±5° of the required bearing for the NDB, or within ±2NM of the DME arc." |
| same, para 1.22.2 (the sentence the Note qualifies) | pilot rule (Australia) | "Further descent, after the reversal procedure, must not be started until established on the inbound track." |
| AIP Australia ENR 1.5 para 2.6.2 | pilot information | "Segment parameters are defined in ICAO PANS OPS." |

The ICAO source this wording is widely attributed to (PANS-OPS, Doc 8168) was **not read** (sold; see "Not
obtained"). The Australian text is the only saved primary text with a half-scale definition. It is a **pilot**
rule about when to descend, not an ATC separation rule, and it gives no directional tolerance for ILS, VOR or GNSS.

### Q1.5 ICAO parallel-approach text: "established" = inbound on the localizer **and within the NOZ**

From SOIR (ICAO guidance manual, 2004, which reproduces the then PANS-ATM 6.7.3; the current Doc 4444 text was
not read):

| ¶ (SOIR) | kind | exact quote |
|---|---|---|
| **2.2.1.5** (PDF p. 15, printed 2-3; independent, "Mode 1") | ICAO guidance quoting PANS-ATM | "A minimum of 300 m (1 000 ft) vertical separation or, subject to radar system and radar display capabilities, a minimum of 5.6 km (3.0 NM) radar separation shall be provided at least until 19 km (10 NM) from the threshold and until aircraft are established: a) inbound on the ILS localizer course and/or MLS final approach track; and b) within the normal operating zone (NOZ)." |
| 2.2.1.4 (PDF p. 14, printed 2-2) | ICAO guidance | "…the final vector shall enable the aircraft to intercept the ILS localizer course or MLS final approach track at an angle not greater than 30 degrees and to provide at least 2 km (1.0 NM) straight and level flight prior to ILS localizer course or MLS final approach track intercept. The vectors shall also enable the aircraft to be established on the ILS localizer course or MLS final approach track in level flight for at least 3.7 km (2.0 NM) prior to intercepting the ILS glide path…" |
| 2.2.1.7 (PDF p. 15) | ICAO guidance | "The low-side altitude should be such that the aircraft will be established on the ILS localizer course or MLS final approach track well before ILS glide path or specified MLS elevation angle interception." |
| Figure 2-2 (PDF p. 18, printed 2-6) | ICAO guidance | "Example of spacing of NOZs and NTZ": "350 m (1 150 ft)" NOZ, "610 m (2 000 ft)" NTZ, "350 m (1 150 ft)" NOZ, the example for "the 1 310 m (4 300 ft) runway spacing" |
| 2.3.2.2 (PDF p. 21, printed 2-9; dependent, "Mode 2") | ICAO guidance | "The minimum radar separation to be provided between aircraft established on the ILS localizer course and/or MLS final approach track shall be: … b) 3.7 km (2.0 NM) between successive aircraft on adjacent ILS localizer courses or MLS final approach tracks" (the FAA value is 1.0 / 1.5 / 2 NM by spacing, 5-9-6 a2–a4) |

### Q1.6 TERPS: where "established" lies along the approach

| source | kind | exact quote |
|---|---|---|
| TERPS App. E §1 ¶3a (PDF p. 457, printed E-1) | guidance (App. E "is not directive … it is information only") | "For current simultaneous operations, ATC applies approved separation until participating aircraft are established on parallel FACs." |
| TERPS App. E §1 ¶5 (PDF p. 459, printed E-3) | guidance | "The safety studies that support simultaneous independent approaches, generally, are based on the assumption that standard separation, either 1000 feet vertical or 3-NM separation, is maintained until participating aircraft are established on the final approach course (FAC), or the turn on to the extended FAC and that an NTZ begins at the point where 1000 feet vertical or 3-NM separation will no longer be provided." |
| TERPS App. E §2 ¶4 (PDF p. 462, printed E-6) | guidance | "[The NTZ] must begin at or before the farthest point in the adjacent runway pair where any aircraft established on the approach will no longer be provided 1000 feet vertical or 3-NM separation (point “S” in figure E-3)." |
| TERPS App. E §2, Note after ¶5 (PDF p. 463, printed E-7) | guidance | "For triple approaches, the highest GS intercept altitude should be associated with the approach to the center runway and that intercept point establishes were [sic] point S is located for the other two runways." |
| TERPS 15-2-4 b (PDF p. 376, printed 15-3) | design rule | "The maximum intercept angle for the route is the same (20 degrees or 30 degrees as stated in Order JO 7110.65) as would be used for radar vectors. Also, the intercept point with the FAC extended must be designed to be at or outside the intercept altitude/point (depicted as “Point S” …) beyond which ATC no longer provides a minimum of 1000 feet vertical or 3-NM separation." |
| TERPS 15-5-4 b(1)(a) (PDF p. 391, printed 15-18; EoR designs) | design rule | "The intercept angle of the last leg prior to FAC (intercept leg) must be 10 degrees or less." |
| TERPS App. E §2 ¶6c (PDF p. 463) | guidance | "Results of safety studies indicate that a 10-degree intercept to the final approach course will decrease the probability of overshoots and to minimize FMA and TCAS alerts especially for runways spaced less than 4800 feet apart." |
| TERPS App. E §5 ¶3c (PDF p. 477, printed E-21; EoR) | guidance | "An aircraft should not be considered established on an approach unless the procedure is designed such that the controller can verify that the flight crew is flying the approach for with [sic] they were cleared." |

### Q1.7 Pilot test standards (lateral tolerance on final, not a definition)

| source | kind | exact quote |
|---|---|---|
| ACS-8C IR.VI.B.S9 (PDF p. 22, printed 16; Task B. Precision Approach) | test standard | "Maintain altitude ±100 feet, selected heading ±10°, airspeed ±10 knots, no more than ¾ scale CDI deflection, and accurately track radials, courses, or bearings, prior to beginning the final approach segment." |
| ACS-8C IR.VI.B.S12 | test standard | "Maintain a stabilized final approach from the final approach fix (FAF) to DA/DH allowing no more than ¾-scale deflection of either the vertical or lateral guidance indications…" |
| ACS-8C App. 3 (PDF p. 40, printed 34) | test standard | "As markings on flight instruments vary, a ¾ scale deflection of either vertical or lateral guidance is deemed to occur when it is displaced ¾ of the distance that it may be deflected from the indication representing that the aircraft is on the correct flight path." |
| ACS-11A AA.VI.E.S12 (PDF p. 49, printed 42; Task E. Precision Approaches) | test standard (ATP) | "Maintain a stabilized final approach from the Final Approach Fix (FAF) to DA/DH allowing no more than ¼-scale deflection of either the vertical or lateral guidance indications…" |

### Q1.8 What the sources support (Q1)

What the text says:
- **No FAA ATC text gives a numeric test for "established on the (parallel) final approach course".** The P/CG
  definition is qualitative. 7110.65BB uses the word in 5-9-6 b1 and 5-9-7 a1 without a lateral or directional
  number. The only numeric FAA definition is the AIM's for **RNAV/RNP**: within 1 × the segment's required
  accuracy (AIM 5-5-16 a11, pilot guidance).
- **No FAA text read gives a half-scale (or other deflection) test for "established" on a localizer.** The half-scale wording was found
  only in AIP Australia ENR 1.5 (a pilot descent rule, ICAO-derived). The FAA ACS uses ¾-scale (instrument
  rating) and ¼-scale (ATP) as **test tolerances** on the final segment, not as a definition.
- **The full-scale width is defined**: 700 ft (213.4 m) total at the threshold (AIM 1-1-9 b2; USSFIM 15.4.f(3)
  "linear sector width of 700 ft" at Point T, sector ≤ 6°; TERPS App. E ±350 ft (106.7 m), ±3° at most).
  Half-scale is the 75 µA line (USSFIM "Half Course Sector").
- **The ICAO parallel-approach text makes "established" a lateral zone, not a deflection**: inbound on the
  localizer **and within the NOZ** (SOIR 2.2.1.5, ICAO 2004 guidance). The FAA has the NOZ/NTZ geometry (NTZ
  2,000 ft (609.6 m) wide; NOZ 700 ft (213.4 m) when RCLS ≤ 3,400 ft (1,036.3 m)) but does not use the NOZ as the
  definition of "established" in the text read. (arithmetic) With a 2,000 ft NTZ midway between the courses, the
  NOZ on each side is (spacing − 2,000 ft)/2: 1,150 ft (350.5 m) at 4,300 ft spacing (as SOIR Figure 2-2 shows),
  about 2,000 ft (609.6 m) at 6,000 ft.
- **Where along the approach.** The texts place "established on the localizer/FAC" **before** glide-path
  intercept: SOIR 2.2.1.4 (established in level flight ≥ 2.0 NM (3,704 m) before glide-path intercept) and 2.2.1.7;
  7110.65BB 5-9-7 d4 (≥ 1 mile of straight flight before the FAC intercept); AIM 5-4-15 b1 (altitude held until
  glidepath intercept); TERPS App. E (point S at the glide-slope intercept, the NTZ begins there). FIG 5-9-1
  Example 4 (README §8) is established 8 NM out. None of these restricts "established" to inside the FAF.
- **Directional tolerance.** No text read gives a track or heading tolerance for being established. The angles in
  the text are **intercept** limits: 30° (AIM 5-4-15 b1, SOIR 2.2.1.4), 20°/30° (TBL 5-9-1, TERPS 15-2-4 b), 10° for
  EoR TF intercept legs (TERPS 15-5-4 b(1)(a)). The only heading number in a tolerance is the ACS "selected heading
  ±10°" before the final segment (a test standard). AIP Australia's "±5° of the required bearing" is for an NDB
  bearing, not a track angle.
- **Vertical.** AIM 5-4-7 f NOTE 2 and 7110.65BB 4-8-1 b NOTE 3 make "below the published altitude" a reason
  for **not** established; neither gives a lateral number.

What the text does not say:
- It does not say who measures "established" for 5-9-6 b1 or how (radar position, pilot report, NOZ, deflection).
  (reading) In practice an ATC rule applied to radar positions; the text only offers the NOZ (ICAO) and the
  radar-target centre rule for the NTZ (5-9-7 d6 NOTE 2).
- It does not give a distance from the threshold at which dependent aircraft become "established".

---

## Q2. Parallel runways 4,300 ft apart or more, and KSMF

### Q2.1 7110.65BB 5-9-7 / 5-9-8 / 5-9-10 conditions by spacing (ATC rules)

Pages: PDF pp. 363–366 (printed 5-9-9 to 5-9-12) and pp. 369–370 (5-9-10).

| ¶ | condition | exact quote |
|---|---|---|
| 5-9-7 a2 | dual, standard surveillance | "Dual parallel runway centerlines are at least 3,600 feet apart, or dual parallel runway centerlines are at least 3,000 feet apart with a 2.5° to 3.0° offset approach to either runway." |
| 5-9-7 a3(d) | high fields | "Parallel approaches to airports where the airport field elevation is more than 2,000 feet MSL require the use of the final monitor aid (FMA) system." |
| 5-9-7 b, b1, b3 | high update rate (HUR) | "At locations with high update rate surveillance capable of update rates of 1.2 seconds or faster, and where fusion display mode is utilized…" / "Dual parallel runway centerlines are at least 3,100 feet apart, or … at least 2,500 feet apart with a 2.5° to 3.0° offset…" / "A surveillance update rate of at least 1.2 seconds is required for monitoring the no transgression zone (NTZ)…" |
| **5-9-7 c, c1** | **FMA below 4,300 ft** | "A color digital display set to a 4 to 1 (4:1) aspect ratio (AR) with visual and aural alerts, such as the STARS final monitor aid (FMA), and a surveillance update rate at 4.8 seconds or faster must be used to monitor approaches where: 1. Dual parallel runway centerlines are at least 2,500 and less than 4,300 feet apart." |
| **5-9-7 c NOTE** | **no FMA from 4,300 ft, low fields** | "At locations where the airfield elevation is 2000 feet or less, FMA is not required to monitor the NTZ for runway centerlines 4,300 feet or greater for dual runways, and 5,000 feet or greater for triple operations." |
| **5-9-7 d NOTE** | **charts** | "Simultaneous independent approaches may only be conducted where instrument approach charts specifically authorize simultaneous approaches." |
| 5-9-7 d1–d3 | conditions | "Straight‐in landings will be made." / "All appropriate communication, navigation, and surveillance systems are operating normally." / "Inform aircraft that simultaneous independent approaches are in use, or when runway centerlines are less than 4,300 feet, PRM approaches are in use, prior to aircraft departing an outer fix." |
| 5-9-7 d5 | NTZ | "An NTZ is established an equal distance between extended runway final approach courses and must be depicted on the monitor display. The primary responsibility for navigation on the final approach course rests with the pilot." |
| 5-9-7 d6, d6 NOTE 1 | monitoring | "Monitor all approaches regardless of weather." / "Separate monitor controllers, each with transmit/receive and override capability on the local control frequency, must ensure aircraft do not penetrate the depicted NTZ." |
| 5-9-7 d7 | comms | "Communications transfer to the tower controller's frequency must be completed prior to losing 1,000 feet vertical or 3 miles radar separation between aircraft." |
| 5-9-7 e4(c) | end of monitoring | "The aircraft is 1 mile or less from the runway threshold, if procedurally required and contained in facility directives." |
| **5-9-8 a, b** (PDF p. 366) | **PRM below 4,300 ft** | "PRM approaches may only be conducted when charted in the approach title, and where instrument approach charts specifically authorize simultaneous approaches." / "PRM approaches must be assigned when conducting instrument approaches to dual and triple parallel runways with runway centerlines separated by less than 4,300 feet." |
| 5-9-10 b, d NOTE (PDF pp. 369–370) | no final monitors above 9,000 ft | "…runway centerlines that are separated by more than 9,000 feet with a field elevation at or below 5,000 feet MSL, or 9,200 feet … above 5,000 feet MSL" / "There is no requirement for establishment of a NTZ." |

The same thresholds are in the facility order, with the chart annotation as a condition:

| ¶ | kind | exact quote |
|---|---|---|
| 7210.3EE 10-4-10 a1 (PDF p. 294, printed 10-4-6) | ATC rule (facility) | "Dual parallel runway centerlines are at least 3,600 feet apart, or dual parallel runway centerlines are at least 3,000 feet apart with a 2.5º to 3.0º offset approach to either runway." |
| **7210.3EE 10-4-10 c** (PDF p. 295, printed 10-4-7) | ATC rule (facility) | "Instrument approach procedures are annotated with “simultaneous approach authorized.”" |
| 7210.3EE 10-4-10 g (PDF p. 296) | ATC rule (facility) | "When simultaneous approaches are being conducted, the pilot is expected to inform approach control, prior to departing an outer fix, if the aircraft does not have the appropriate airborne equipment or they do not choose to conduct a simultaneous approach. Provide individual handling to such aircraft." |

Procedure design (TERPS 8260.3G, design rules; PDF pp. 374–377):

| ¶ | exact quote |
|---|---|
| 15-1-1 | "SIPIA operations use approaches, authorized by chart notes, to parallel runways spaced at least 4300 feet apart." |
| **15-1-6 a** | "Dual SIPIA operations. Missed approach courses must have a combined divergence of at least 45 degrees until other means of separation are provided." |
| 15-1-8 b(1) (PDF p. 375, printed 15-2) | "Include the type of operation (such as dependent, independent, or both, SCP, SOIA) to be authorized for the approach." (information to put in the procedure package) |
| 15-2-1 | "…SCP operations to parallel runways spaced less than 4300 feet but at least 3000 feet apart (in certain instances, at least 2500 feet apart…)." |
| App. E §2 ¶4 | "A 2000 feet wide area is designated equidistant between the FACs for each runway pair … For runways separated by at least 4300 feet, the NTZ ends when abeam the first approach end of runway landing threshold also called the LTP." |

Pilot side:

| source | kind | exact quote |
|---|---|---|
| AIM 5-4-15 a (PDF p. 436, printed 5-4-44) | pilot information | "An approach system permitting simultaneous approaches to parallel runways with centerlines separated by at least 4,300 feet. Separation between 4,300 and 9,000 feet (9,200' for airports above 5,000') utilizing NTZ final monitor controllers. … Staggered radar separation procedures are not utilized. … A chart note identifies that the approach is authorized for simultaneous use." |
| AIM 5-4-15 a NOTE | pilot information | "ATC does not use the word independent or parallel when advertising these operations on the ATIS." |
| AIM 5-4-14 d NOTE (PDF p. 435, printed 5-4-43) | pilot information | "ATC will not specifically identify these operations as being dependent when advertised on the ATIS." |
| **AIM 5-4-13 b** (PDF p. 433, printed 5-4-41) | pilot information | "Depending on weather conditions, traffic volume, and the specific combination of runways being utilized for arrival operations, a runway may be used for different types of simultaneous operations, including closely spaced dependent or independent approaches." |
| P/CG SIMULTANEOUS ILS APPROACHES | definition | "An approach system permitting simultaneous ILS approaches to airports having parallel runways separated by at least 4,300 feet between centerlines." |
| IPH p. 4-64 (PDF p. 204) | guidance | "An independent approach eliminates the need for staggered approaches and aircraft may be side by side or pass if speeds are different." |

### Q2.2 What a "simultaneous approach authorized" chart note does and does not say

| source | kind | exact quote |
|---|---|---|
| **8260.19K 8-6-12 o(8), (8)(a)** (PDF p. 298, printed 8-93) | design rule (charting) | "Simultaneous dependent and independent approach operations. When ATC has determined that certain instrument approach procedures meet the requirements to support either of these operations, the chart must be annotated to indicate that the approach is authorized to be conducted simultaneously with another runway." / "…Enter in the “Notes” section: “CHART NOTE: SIMULTANEOUS APPROACH AUTHORIZED.”" |
| **TERPS App. E §1 ¶6e** (PDF p. 461, printed E-5) | guidance | "…it is essential that the local ATC procedures authorizing those operations specifically indicate the authorized/unauthorized runway pairs, specific approaches (if only some approaches are authorized) and the type of operation, such as independent/dependent, duals/trips/quads and routes/IAFs excluded, if any. That is especially important due to changes to the publishing requirements that no longer require the approach plate chart notes to state the runway pairs or specific approaches authorized for simultaneous operations." |
| IPH p. 4-64 (PDF p. 204) | guidance | "As procedures are revised, the chart note will be modified to indicate “Simultaneous approach authorized” but will not list the other runways or approach types as that detailed information will normally be transmitted in the ATIS or by ATC. For example, pilots flying into Sacramento, California, may encounter parallel approach procedures. [Figure 4-44]" |
| IPH p. 4-64/4-65 (PDF pp. 204–205) | guidance | "When there is no chart note stating, “Simultaneous approaches authorized”, standard separation is used between aircraft on parallel approaches." |

IPH Figure 4-44 (PDF p. 213) is an old KSMF plate ("ILS or LOC RWY 16R", valid "16 DEC 2010 to 13 JAN 2011",
before the runways were renumbered 17/35). It is not evidence of today's authorization.

### Q2.3 KSMF charts, d-TPP cycle 2611

All 14 KSMF instrument approach procedures in the cycle 2611 d-TPP metafile were saved and read (text extracted
with `pdftotext`; ILS or LOC RWY 17L, ILS or LOC RWY 35L and RNAV (GPS) Y RWY 17R also checked as images).

| plate (file in `papers/`) | amendment | chart note on simultaneous approaches (exact) | missed approach (exact, start) |
|---|---|---|---|
| ILS or LOC RWY 17L (`…05490IL17L.pdf`) | Amdt 4D 23FEB23 | "Simultaneous approach authorized." | "Climb to 500 then climbing left turn to 3000 direct SAC VORTAC and hold." |
| ILS RWY 17L (SA CAT II) (`…05490I17LSAC2.pdf`) | Amdt 4D 23FEB23 | "Simultaneous approach authorized." | same as 17L |
| ILS or LOC RWY 17R (`…05490IL17R.pdf`) | Amdt 16E 23FEB23 | "Simultaneous approach authorized." | "Climb to 500 then climbing right turn to 2000 on heading 350° and SAC VORTAC R-329 to GRIME INT/SAC 35.2 DME and hold." |
| ILS RWY 17R (SA CAT I) (`…05490I17RSAC1.pdf`) | Amdt 16E 23FEB23 | "Simultaneous approach authorized." | same as 17R |
| ILS RWY 17R (CAT II - III) (`…05490I17RC2_3.pdf`) | Amdt 16E 23FEB23 | "Simultaneous approach authorized." | same as 17R |
| RNAV (GPS) Y RWY 17L (`…05490RY17L.pdf`) | Amdt 3B 23FEB23 | "Simultaneous approach authorized. LNAV procedure NA during simultaneous operations. Use of FD or AP required during simultaneous operations." | "Climb to 500 then climbing left turn to 3000 direct ORRCA and hold." |
| RNAV (GPS) Y RWY 17R (`…05490RY17R.pdf`) | Amdt 2D 23FEB23 | "Simultaneous approach authorized. Use of FD or AP required during simultaneous operations. LNAV procedure NA during simultaneous operations." | "Climb to 500 then climbing right turn to 2000 direct GRIME and hold." |
| ILS or LOC RWY 35L (`…05490IL35L.pdf`) | Amdt 8 24MAR22 | **none** | "Climb to 500 then climbing left turn to 2000 on heading 320° and SAC VORTAC R-329 to GRIME INT/SAC 35.2 DME and hold." |
| RNAV (GPS) Y RWY 35L (`…05490RY35L.pdf`) | Amdt 3A 23FEB23 | **none** | "Climb to 800 then climbing left turn to 2000 direct GRIME and hold." |
| RNAV (GPS) Y RWY 35R (`…05490RY35R.pdf`) | Amdt 2A 23FEB23 | **none** | "Climb to 800 then climbing left turn to 2000 direct GRIME and hold." |
| RNAV (RNP) Z RWY 17L, 17R, 35L, 35R (`…05490RRZ*.pdf`) | Amdt 2 24MAR22 | **none** | — |

There is no ILS to runway 35R in the cycle. No KSMF plate has "PRM" in its title. The KSMF Chart Supplement entry
(SW, 29 OCT 2026 to 24 DEC 2026, p. 262) lists the runways (17L–35R "H8605X150", 17R–35L "H8598X150") and the three
ILS facilities, and says nothing about simultaneous approaches. **No saved text gives the KSMF centerline spacing**
(the ~6,000 ft is the project's measurement; README §5 item 3).

### Q2.4 What the sources support (Q2)

What the text says:
- **Spacing alone does not make an operation independent.** For dual parallels with standard surveillance,
  independent approaches are permitted from 3,600 ft (1,097.3 m) (5-9-7 a2), but the dependent standard 5-9-6
  also covers 2,500–9,000 ft (762–2,743.2 m): 1.5 NM (2,778 m) diagonal for 3,600–8,300 ft and 2 NM (3,704 m) for
  8,300–9,000 ft. Between 3,600 and 9,000 ft both are in the text; which one runs is the facility's choice for
  the runway pair (AIM 5-4-13 b: "a runway may be used for different types of simultaneous operations").
- **4,300 ft is the threshold for equipment and PRM, not for independence.** Below 4,300 ft (1,310.6 m) an
  independent operation needs the FMA display with 4.8 s or faster update (5-9-7 c1) and PRM approaches
  (5-9-8 b); from 4,300 ft at a field at or below 2,000 ft MSL neither is required (5-9-7 c NOTE). Monitor
  controllers and an NTZ are required up to 9,000 ft (5-9-7 d5–d6, 5-9-10). 3,100 ft (944.9 m) with HUR
  (5-9-7 b1). The P/CG "SIMULTANEOUS ILS APPROACHES" and the AIM 5-4-15 a "at least 4,300 feet" describe the
  non-PRM system, consistent with this.
- **Every simultaneous operation needs the chart authorization** (5-9-6 b NOTE 2, 5-9-7 d NOTE, 5-9-8 a,
  5-9-10 a; 7210.3EE 10-4-10 c). Without it, the IPH (guidance) says standard separation applies between
  aircraft on parallel approaches.
- **Other conditions of 5-9-7**: straight-in landings, all CNS normal, aircraft informed (ATIS), ≥ 1 mile straight
  flight before the FAC intercept, an NTZ depicted and monitored by separate monitor controllers with override,
  communications transferred to tower before losing 1,000 ft / 3 miles. Design side: missed approach courses with
  ≥ 45° combined divergence (TERPS 15-1-6 a).
- **KSMF.** In cycle 2611 the runway 17L and 17R ILS and RNAV (GPS) Y plates carry "Simultaneous approach
  authorized."; the runway 35L/35R plates and the four RNAV (RNP) Z plates carry no such note, and there is no
  ILS 35R. The 17L and 17R missed approaches turn left and right respectively (the divergence angle was not
  computed). The field elevation is 27 ft, so 5-9-7 c NOTE (≤ 2,000 ft) applies if the spacing is ≥ 4,300 ft.

What the text does not say:
- **The charts do not say whether KSMF runs dependent or independent approaches on 17L/17R.** The note
  "SIMULTANEOUS APPROACH AUTHORIZED" is the same note for dependent and independent operations (8260.19K
  8-6-12 o(8)); the type is in local ATC procedures (TERPS App. E §1 ¶6e) and the procedure package (TERPS
  15-1-8 b(1)), neither of which is public in the sources read. The ATIS does not say "dependent" or
  "independent" either (AIM 5-4-14 d NOTE, 5-4-15 a NOTE).
- (reading) For 35L/35R, the absence of the note means the text authorizes **no** simultaneous approach (dependent
  or independent) to those runways under 5-9-6/5-9-7 in this cycle; visual approaches (7-4-4, README §2.7) are a
  separate rule and are not covered by the chart note.
- Nothing read says whether NorCal TRACON actually conducts simultaneous approaches to 17L/17R on a given day,
  or under which standard.

---

## Not obtained

| item | why |
|---|---|
| ICAO Doc 8168 PANS-OPS Vol I (the ICAO "established" = half full-scale wording) | sold by ICAO; no official free copy found. Only AIP Australia's wording was read |
| ICAO Doc 4444 PANS-ATM, current 6.7.3 (parallel approaches, NOZ/NTZ, "established") | sold (README §3.1); SOIR (2004) used instead, which may differ from the 16th edition with Amendments 7–13 |
| ICAO Annex 10 Vol I (localizer course sector, 3.1.3.10) | sold; the FAA USSFIM and AIM values were used |
| An FAA list of airports or runway pairs authorized for simultaneous **independent** approaches, and NorCal TRACON's facility directive / LOA for KSMF | not public in the sources found; TERPS App. E says this list lives in "local ATC procedures" |
| An FAA-published KSMF centerline spacing | the Chart Supplement and the airport diagram do not print it; the FAA NASR runway-end coordinates were not downloaded |
| The IPH 2017 Figure 4-44 note text | the figure is a 2010 image of the old 16R plate; not legible as text, and superseded |
