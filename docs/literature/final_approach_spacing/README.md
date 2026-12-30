# Spacing on the final approach of IFR arrivals: what controllers and pilots do (2026-11-16)

Why this folder exists: the D310 separation mask restricts **speed first** for an aircraft established on final
(`docs/learning/ts_transformer/two_tier/` design, D310). The question is how real ATC handles spacing once an arrival
is on final, and where speed control stops. Controllers use speed, vectors, altitude, cancellation and go-around. Pilots
have stabilization limits that turn a late speed change into a go-around. This folder quotes the primary text for both
sides. The minimum spacing values themselves (3 NM, 2.5 NM, wake) are in `../arrival_separation/README.md` and are not
repeated here (§5).

How to read it (the convention of `../arrival_separation/README.md`):
- **Quotes are copied** from `pdftotext -layout` of the PDFs (or the saved HTML). Each is kept under about 30 words, and
  "…" marks a cut. Paragraph numbers are printed with ASCII hyphens; the PDFs print a Unicode minus.
- **"PDF p."** is the page of the PDF file, not the printed page number.
- **"(reading)"** marks a step the text does not state. Distances in metres appear only in reading lines
  (1 NM = 1,852 m; 1 ft = 0.3048 m). In 7110.65BB "miles" means nautical miles (1-2-1 k; see `../arrival_separation/` §2.9).
- **Nothing is filled from memory.** "Not verified" (§7) lists everything that was looked for and not found.
- **Primary** = the regulator's or standard-setter's own text. **Secondary** = a text that reports another document
  (here: the US AIP reporting ICAO Doc 4444; the UK CAA's MATS as a national text close to ICAO).

## At a glance

| question | rule | paragraph | source kind |
|---|---|---|---|
| Where does ATC speed control stop (US)? | No speed adjustment "Inside the final approach fix on final or a point 5 miles from the runway, whichever is closer to the runway" | 7110.65BB 5-7-1 b4 (PDF p. 339); AIM 4-4-12 g (p. 285, "should not") | primary |
| Minimum assigned speeds near the runway (US) | turbojet ≥ 170 kt, prop ≥ 150 kt within 20 flying miles of the threshold; "Lower speeds may be assigned when operationally advantageous" | 7110.65BB 5-7-3 c, f (pp. 343–344); AIM 4-4-12 d (p. 283, "recommended minimums") | primary |
| Approach clearance and speeds (US) | an approach clearance cancels assigned speeds unless restated | 7110.65BB 5-7-1 c, d (p. 339); AIM 4-4-12 g (p. 285) | primary |
| In-trail compression (US) | "Reduce the trailing aircraft first" / "Increase the leading aircraft first" | 7110.65BB 5-7-1 a3(a) (p. 339) | primary |
| Where speed control stops (ICAO) | Doc 4444 4.6.3.7 is the paragraph; the US difference is "inside Final Approach Fix or 5 NM from runway end". The ICAO value itself was not read | US AIP GEN 1.7 (Amdt 1, 2026-07-09) | secondary |
| Where speed control stops (UK, ICAO-based) | "…should not be applied to aircraft after passing a point 4 NM from the threshold on final approach." | CAP 493 Ed. 12, S1 Ch 12 §2.5 (PDF p. 162) | primary for the UK; secondary for ICAO |
| Altitude on final (US) | assigned altitudes hold only "until established"; then published altitudes apply. No text found that assigns a new altitude to an aircraft established on final, except go-around, cancel, breakout and 5-9-11 | 7110.65BB 4-8-1 b2, 5-9-4 c2; AIM 5-4-6 h1, 5-5-4 a3(b) | primary (+ reading) |
| Tools when spacing on final fails (US) | GO AROUND, CANCEL APPROACH CLEARANCE, breakout (TRAFFIC ALERT … TURN … CLIMB), "control instructions … to increase separation", 360/270, extend downwind, vectors across final for spacing | 3-8-1, 4-8-1, 5-6-2 b, 5-9-3, 5-9-7 e3, 5-9-11, P/CG | primary |
| Who keeps in-trail separation on final (US) | the radar final controller | 7110.65BB 5-9-5 a (p. 360) | primary |
| Pilot stabilization gates | stabilized by 1,000 ft above airport elevation (IMC) / 500 ft (VMC); speed ≤ VREF + 20 kt and ≥ VREF; otherwise go around | FSF ALAR BN 7.1 (2009) p. 2; ICAO RASG-APAC model AC App. 2; AFH 3C ch. 16 (0–10 kt above target by 500 ft) | FSF / RASG: industry and ICAO-regional guidance; AFH: FAA |
| AC 120-71B gates | **not in it**: "The stabilized approach criteria has been removed from this AC…" | AC 120-71B §1.3 (PDF p. 7) | primary |
| Minimum spacing on final | pointer only | `../arrival_separation/README.md` §2.1–2.4 | — |

## 1. Sources

### 1.1 Already in the repository (not downloaded again)

| document | edition / effective | paragraphs read | local copy |
|---|---|---|---|
| FAA Order **JO 7110.65BB** *Air Traffic Control*, consolidated, with the Pilot/Controller Glossary (P/CG) at its end | Basic 2/20/25, Chg 1 8/7/25, Chg 2 1/22/26, **Chg 3 7/9/26**. Every page of section 5-7 is dated 2/20/25 | 3-6-4 a; 3-8-1; 4-8-1 a5, a6, phraseology, b2 + NOTE 3; 5-6-1 a; 5-6-2 b; 5-6-3 NOTE; 5-7-1…5-7-4; 5-9-1…5-9-6; 5-9-7 d4, e2, e3; 5-9-8 b; 5-9-10 c4, d; 5-9-11; P/CG APPROACH GATE, BREAKOUT, ESTABLISHED, FINAL, GO AROUND, MAKE SHORT APPROACH, SPEED ADJUSTMENT | `../runway_assignment/official/FAA_Order_JO_7110.65BB_Air_Traffic_Control_w_Chg1-3_2026-07-09.pdf` (927 pp.) |
| FAA **AIM** | Basic 2/20/25 with Changes 1–3, **effective 7/9/26** | 4-4-12; 4-4-13; 5-4-3 b1; 5-4-5 b4; 5-4-6 h1; 5-4-16 c, g7(a); 5-5-4 a3; 5-5-9 | `../runway_assignment/official/FAA_AIM_Aeronautical_Information_Manual_w_Chg1-3_2026-07-09.pdf` (918 pp.; byte-identical to `../../regulation/FAA_AIM_2026-07-09.pdf`, md5 `ac048986…`) |
| FAA **Airplane Flying Handbook** FAA-H-8083-3C, ch. 16 *Transition to Jet-Powered Airplanes* | 3C (the year is not printed in the chapter file) | "Stabilized Approach" (PDF pp. 21–22, printed 16-21/16-22) | `../../regulation/FAA_Airplane_Flying_Handbook_3C_Ch16.pdf` |
| FAA **AC 91-79B** *Aircraft Landing Performance and Runway Excursion Mitigation* | 8/28/23; cancels AC 91-79A | §1.4, §5.2.1, §5.2.2 | `../../regulation/FAA_AC_91-79B_2023.pdf` |
| **Regulation (EU) No 965/2012** (Air Operations), consolidated | consolidated text 2026-02-22 | Annex I def. (109); CAT.OP.MPA.115 | `../../regulation/EU_Regulation_965-2012_consolidated_2026-02-22.pdf` (PDF pp. 34, 148) |
| ICAO **RASG-APAC** *Model Advisory Circular for Air Operators: SOPs for Flight Deck Crewmembers* | Version 2, 18 Nov 2022 | Appendix 2 *Stabilized Approach: Concepts and Terms* | `../../regulation/ICAO_RASG_APAC_Model_AC_SOP_V2_2022.pdf` (PDF pp. 32–33) |
| `../go_around/README.md` | 2026-10-02 | go-around, cancel approach clearance, missed approach | reused in §4, not repeated |
| `../arrival_separation/README.md` | 2026-09-14 … 11-02 | §8 (D92 and the speed-word mask), §9 (numeric "established") | cited in §2, §3, §5 |

### 1.2 New in `papers/` (re-fetch with `./download.sh`)

| document | edition / effective | paragraphs read | local copy | kind |
|---|---|---|---|---|
| FAA **AC 120-71B** *Standard Operating Procedures and Pilot Monitoring Duties for Flight Deck Crewmembers* | 1/10/17; cancels AC 120-71A | §1.2, §1.3 | `papers/FAA_AC_120-71B.pdf` (34 pp.) | primary |
| **Flight Safety Foundation ALAR Briefing Note 7.1** *Stabilized Approach* | "Copyright © 2009 Flight Safety Foundation" (ALAR Tool Kit) | all (5 pp.) | `papers/FSF_ALAR_Briefing_Note_7.1_Stabilized_Approach_2009.pdf` (the SKYbrary bookshelf copy; flightsafety.org's old URL answers 404) | industry guidance |
| **US AIP GEN 1.7** *Differences From ICAO Standards, Recommended Practices and Procedures* | AIP **Amendment 1, effective 07/09/2026** (index page) | the "PANS ATM Doc 4444 16th Edition" rows 4.6.1.5, 4.6.3.2, 4.6.3.7 | `papers/US_AIP_GEN_1.7_Differences_from_ICAO_Amdt1_eff2026-07-09.html`, `papers/US_AIP_index.html` | primary for the US differences; secondary for Doc 4444 |
| UK CAA **CAP 493** *Manual of Air Traffic Services – Part 1* | **Twelfth Edition, 31 October 2025** | S1 Ch 12 §1–2 (Speed Control); S2 Ch 1 §19.5, §19C.1; App. F §3.9 | `papers/UK_CAA_CAP_493_MATS_Part_1_Ed12_eff2025-10-31.pdf` (432 pp.; PDF pp. 161–162, 179, 181, 408) | primary for UK ATC; a national text, **not** ICAO's |

## 2. Speed adjustment on final

### 2.1 FAA JO 7110.65BB section 5-7 (controller), PDF pp. 339–345

| ¶ | quote |
|---|---|
| 5-7-1 (p. 339) | "Keep speed adjustments to the minimum necessary to achieve or maintain required or desired spacing. Avoid adjustments requiring alternate decreases and increases. Terminate speed adjustments when no longer needed." |
| 5-7-1 NOTE | "It is the pilot's responsibility and prerogative to refuse speed adjustment that he/she considers excessive or contrary to the aircraft's operating specifications." |
| 5-7-1 a1 | "Determine the interval required and the point at which the interval is to be accomplished." |
| 5-7-1 a2(b) | "Speed adjustments are not achieved instantaneously. Aircraft configuration, altitudes, and speed determine the time and distance required to accomplish the adjustment." |
| **5-7-1 a3(a)** | "Compensate for compression when assigning air speed adjustment in an in-trail situation by using one of the following techniques: (1) Reduce the trailing aircraft first. (2) Increase the leading aircraft first." |
| 5-7-1 a3(d), (e) | "Ensure that aircraft are allowed to operate in a clean configuration as long as circumstances permit." / "Keep the number of speed adjustments per aircraft to the minimum required…" |
| 5-7-1 b | "Do not assign speed adjustment to aircraft:" 1. "At or above FL 390 without pilot consent." 2. "Executing a published high altitude instrument approach procedure." 3. "In a holding pattern." |
| **5-7-1 b4** | "Inside the final approach fix on final or a point 5 miles from the runway, whichever is closer to the runway." |
| 5-7-1 c | "At the time approach clearance or a climb via/descend via clearance is issued, previously assigned speeds must be restated if required." |
| 5-7-1 d | "Approach clearances or climb via/descend via clearances cancel any previously assigned speeds. Pilots are expected to make their own speed adjustments to fly the approach…unless assigned speeds are restated." |
| 5-7-1 g (p. 340) | "Express speed adjustments in terms of knots based on indicated airspeed (IAS) in 5-knot increments." |
| 5-7-1 g NOTE 1 | "Pilots complying with speed adjustment instructions (published or assigned) should maintain a speed within plus or minus 10 knots or 0.02 Mach number of the specified speed." |
| 5-7-2 a (pp. 340–341) | "Instruct aircraft to: 1. Maintain present/specific speed. 2. Maintain specified speed or greater/less. 3. Maintain the highest/lowest practical speed. 4. Increase or reduce to a specified speed…" |
| 5-7-2 phraseology | "MAINTAIN MAXIMUM FORWARD SPEED." / "MAINTAIN SLOWEST PRACTICAL SPEED." / "Reduce speed twenty knots." (example) |
| 5-7-2 NOTE 3 (p. 341) | "…'maintain maximum forward speed' and 'maintain slowest practical speed' are primarily intended for use when sequencing a group of aircraft." |
| 5-7-2 c (p. 341) | "Simultaneous speed reduction and descent can be extremely difficult, particularly for turbojet aircraft. … Specify which action is expected first when combining speed reduction with a descent clearance." |
| **5-7-3 c1** (p. 343) | Turbojet, arrivals below 10,000 ft: "(a) Assign a speed not less than 210 knots…" "(b) Assign a speed not less than 170 knots when the aircraft is within 20 flying miles of the runway threshold." |
| **5-7-3 c2** (p. 344) | Reciprocating and turboprop: "(a) Assign a speed not less than 200 knots, or (b) Assign a speed not less than 150 knots when the aircraft is within 20 flying miles of the runway threshold." |
| 5-7-3 f (p. 344) | "Lower speeds may be assigned when operationally advantageous." |
| 5-7-4 (p. 344) | "Advise aircraft when speed adjustments are no longer needed." a: "…'resume normal speed' when ATC-assigned speed adjustments are no longer required and no published speed restrictions apply." |
| P/CG SPEED ADJUSTMENT (p. 760) | "An ATC procedure used to request pilots to adjust aircraft speed to a specific value for the purpose of providing desired spacing. Pilots are expected to maintain a speed of plus or minus 10 knots…" |
| 5-9-5 b (p. 360), timed approaches | "…maintain the radar separation … until the aircraft is observed to have passed the final approach fix inbound … and is within 5 miles of the runway on the final approach course…" |

No minimum speed is tied to a distance closer than "20 flying miles" (5-7-3 c). 5-7-3 f allows lower speeds.

### 2.2 AIM (pilot side)

| ¶ | quote |
|---|---|
| 4-4-12 a (p. 282) | "ATC will issue speed adjustments to pilots of radar controlled aircraft to achieve or maintain appropriate spacing." |
| 4-4-12 c (p. 283) | "Pilots complying with speed adjustments (published or assigned) are expected to maintain a speed within plus or minus 10 knots or 0.02 Mach number of the specified speed." |
| 4-4-12 d (p. 283) | "When ATC assigns speed adjustments, it will be in accordance with the following recommended minimums:" d2(b): "Within 20 flying miles of the airport of intended landing, a speed not less than 170 knots." d3: "…reciprocating engine or turboprop aircraft within 20 flying miles of the runway threshold … not less than 150 knots." |
| 4-4-12 d NOTE 2 | "When an operational advantage will be realized, speeds lower than the recommended minima may be applied." |
| **4-4-12 g** (p. 285) | "Approach clearances supersede any prior speed adjustment assignments… However, under certain circumstances, it may be necessary for ATC to issue further speed adjustments after approach clearance is issued to maintain separation between successive arrivals." |
| **4-4-12 g** (cont.) | "Speed adjustments should not be assigned inside the final approach fix on final or a point 5 miles from the runway, whichever is closer to the runway." |
| 4-4-12 h | "The pilots retain the prerogative of rejecting the application of speed adjustment by ATC if the minimum safe airspeed for any particular operation is greater than the speed adjustment." |
| 5-5-9 a2(a) (p. 465) | The pilot "Complies with speed adjustments from ATC unless: (a) The minimum or maximum safe airspeed for any particular operation is greater or less than the requested airspeed. In such cases, advises ATC." |
| 5-5-9 b1, b2 | The controller "Assigns speed adjustments to aircraft when necessary but not as a substitute for good vectoring technique." / "Adheres to the restrictions published in FAA Order JO 7110.65…" |
| 5-5-9 b6 | "Gives due consideration to aircraft capabilities to reduce speed while descending." |

### 2.3 ICAO Doc 4444 and an ICAO-based national text (secondary for ICAO)

Doc 4444 was not read (sold; see `../arrival_separation/README.md` §3.1). What the free sources show:

- **US AIP GEN 1.7** (FAA, Amendment 1, effective 07/09/2026), table "PANS ATM Doc 4444 16th Edition", differences listed
  by Doc 4444 paragraph:
  - "4.6.1.5 | The U.S. allows speed adjustments to be assigned in 5 knot increments."
  - "4.6.3.2 | … Doc 4444 uses "Minimum Clean Speed" whereas the US uses "Slowest Practical Speed.""
  - **"4.6.3.7 | In the US, speed control is not to be assigned inside Final Approach Fix or 5 NM from runway end."**
  This identifies **Doc 4444 4.6.3.7** as the paragraph on speed control near the end of the approach and shows that
  the US value differs from it. It does not give the ICAO value.
- **UK CAA CAP 493** (MATS Part 1, Twelfth Edition, 31 October 2025). This is UK ATC's own text, not ICAO's:
  - S1 Ch 12 §2.5 (PDF p. 162): **"Speed control should not be applied to aircraft after passing a point 4 NM from the
    threshold on final approach."** It continues: "…an aircraft should be in its landing configuration and at its final
    approach speed by at least 1,000 ft above the threshold elevation. If agreed by the aircraft operator this may be
    lowered to 500 ft…" and "The higher the speed applied on final approach, the greater the chance of an approach
    becoming unstable, and a missed approach being initiated."
  - §2.4: "Arriving aircraft below FL150 should not be allocated a speed of less than 210 kt (200 kt for propeller
    aircraft) unless within 20 track nautical miles of the runway threshold, at which point the speed may be reduced to
    between 150 and 180 kt."
  - §1.1 (PDF p. 161): "Speed adjustments should be limited to those necessary to establish and/or maintain a desired
    separation/deconfliction minima or spacing…"; §1.2: speed control "should not be applied … (1) In holding patterns…
    (2) In areas of thunderstorms or known turbulence."
  - §2.2: "Instructions for an aircraft to simultaneously maintain a high rate of descent and reduce its speed should be
    avoided."
  - App. F §3.9 (PDF p. 408): "'Minimum clean speed' signifies the minimum speed at which an aircraft can be flown in a
    clean configuration, i.e. without deployment of lift-augmentation devices, speed brakes or landing gear."
- The task's "4 NM" and "20 kt" ICAO values: the **4 NM** is confirmed only in CAP 493 (UK). The **"20 kt"** rule was
  **not** found in any text read (§7).

## 3. Altitude on the final approach

| ¶ | quote |
|---|---|
| 7110.65BB 4-8-1 b2 (p. 283) | "Assigned an altitude to maintain until the aircraft is established on a segment of a published route or instrument approach procedure." (the same as 5-9-4 c2, p. 358) |
| 4-8-1 b NOTE 3 (p. 284) | "An aircraft is not established on an approach until at or above an altitude published on that segment of the approach." |
| 5-9-4 c1 Example 2 (p. 357) | "Four miles from LIMA. Turn right heading three four zero. Maintain two thousand until established on the localizer. Cleared I−L−S runway three six approach." |
| 5-9-1 c (p. 355) | Vector to intercept the final approach course "For a precision approach, at an altitude not above the glideslope/glidepath or below the minimum glideslope intercept altitude specified on the approach procedure chart." |
| 5-9-1 b | "Provide a minimum of 1,000 feet vertical separation between aircraft on opposite base legs unless another form of approved separation is established during turn-on to final approach." |
| 5-9-7 d4 (p. 365; same in 5-9-10 c4, p. 370) | "Clear the aircraft to descend to the appropriate glideslope/glidepath intercept altitude soon enough to provide a period of level flight to dissipate excess speed." |
| P/CG ESTABLISHED (p. 682) | "To be stable or fixed at an altitude or on a course, route, route segment, heading, instrument approach or departure procedure, etc." |
| P/CG FINAL (p. 685) | "Commonly used to mean that an aircraft is on the final approach course or is aligned with a landing area." |
| P/CG APPROACH GATE (p. 652) | "…established along the final approach course 1 mile from the final approach fix on the side away from the airport and will be no closer than 5 miles from the landing threshold." |
| AIM 5-4-3 b1(d) (p. 396) | "When established inbound on the final approach course, radar separation will be maintained… Therefore, once established on the final approach course, pilots must not deviate from it unless a clearance to do so is received from ATC." |
| AIM 5-4-3 b1(e) | "After passing the final approach fix on final approach, aircraft are expected to continue inbound on the final approach course and complete the approach or effect the missed approach procedure…" |
| AIM 5-4-6 h1 (p. 421) | "Maintain the last altitude assigned by ATC until the aircraft is established on a published segment… If already on an established route, or approach or arrival segment, you may descend to whatever minimum altitude is listed…" |
| AIM 5-5-4 a3(b) (p. 463) | The pilot "Maintains the last assigned altitude until established on a segment of a published route or IAP, at which time published altitudes apply." |
| AIM 5-4-5 b4 (p. 401) | For dependent parallels under 2,500 ft with reduced in-trail spacing, "…the pilot should maintain last assigned altitude until established on glide slope." |
| CAP 493 S2 Ch 1 §19C.1 (UK, p. 181) | "…with the exception of instructions to go-around, instructions shall not be issued to aircraft in the final stages of approaching to land that would require it to deviate from its expected flight path…" (it continues: "unless exceptional and overriding safety considerations apply") |

What "established" means in numbers: `../arrival_separation/README.md` §8 (table part 1) and §9. No FAA ATC text defines it numerically.

## 4. When spacing on final becomes insufficient

Go-around, cancel approach clearance and the missed approach are quoted in `../go_around/README.md` (3-8-1, 4-8-1,
4-8-9, AIM 5-4-6 j, 5-4-21, 5-5-5, P/CG GO AROUND, MISSED APPROACH). Here only what concerns spacing:

| ¶ | quote |
|---|---|
| **5-9-5 a** (p. 360) | "Radar final controllers ensure that established separation is maintained between aircraft under their control and other aircraft established on the same final approach course." |
| 3-8-1 (p. 177, tower) | "Establish the sequence of arriving and departing aircraft by requiring them to adjust flight or ground operation, as necessary, to achieve proper spacing." Phraseology: "EXTEND DOWNWIND.", "MAKE SHORT APPROACH.", "CIRCLE THE AIRPORT.", "MAKE LEFT/RIGHT THREE−SIXTY/TWO SEVENTY.", "GO AROUND (additional instructions as necessary)." |
| P/CG MAKE SHORT APPROACH (p. 717) | "Used by ATC to inform a pilot to alter his/her traffic pattern so as to make a short final approach." |
| AIM 4-4-13 (p. 285) | "Tower controllers establish the sequence … They may "HOLD" an aircraft short of the runway…; the controller may instruct a pilot to "EXTEND DOWNWIND" in order to establish spacing…" |
| P/CG GO AROUND (p. 694) | "Instructions for a pilot to abandon his/her approach to landing. … A pilot on an IFR flight plan making an instrument approach should execute the published missed approach procedure or proceed as instructed by ATC…" |
| 4-8-1 phraseology (p. 282) | "CANCEL APPROACH CLEARANCE (additional instructions as necessary) (When it is necessary to cancel a previously issued approach clearance)" |
| 5-6-1 a (p. 335) | "Vector aircraft: a. In controlled airspace for separation, safety, noise abatement, operational advantage, confidence maneuver, or when a pilot requests." |
| 5-6-2 b (p. 336) | "When initiating a vector, advise the pilot of the purpose…" Phraseology: "VECTOR FOR SPACING." |
| 5-6-2 c1 | "When vectoring … assign an altitude to maintain and, if necessary, a speed, when: 1. The vector or approved deviation is off an assigned procedure which contains altitude or speed restrictions, i.e., instrument approach, etc." |
| 5-9-3 (p. 356) | "Inform the aircraft whenever a vector will take it across the final approach course and state the reason…" Example: "EXPECT VECTORS ACROSS FINAL FOR SPACING." |
| 5-9-2 b1, b2 (p. 356) | After interception, deviations "Outside the approach gate: … if necessary, vector the aircraft for another approach." / "Inside the approach gate: inform the pilot of the aircraft's position and ask intentions." |
| **5-9-11** (p. 370) | "…one of the aircraft executes a go-around or has its approach clearance terminated and prior to losing the approved reduced separation, control instructions must be expeditiously issued to increase separation… (for example, altitude and/or lateral separation via divergence)." |
| P/CG BREAKOUT (p. 662) | "A technique to direct aircraft out of the approach stream. In the context of simultaneous (independent) parallel operations, a breakout is used to direct threatened aircraft away from a deviating aircraft." |
| 5-9-7 e3 (pp. 365–366) | "Instruct aircraft on the adjacent final approach course to alter course to avoid the deviating aircraft…" Phraseology: "TRAFFIC ALERT, (call sign), TURN (right/left) IMMEDIATELY HEADING (degrees), CLIMB/DESCEND AND MAINTAIN (altitude)." |
| 5-9-7 e3 NOTE (p. 366) | "For PRM approaches, an instruction that may include a descent … should only be used when there is no other reasonable option… the descent must not put the aircraft below the MVA." |
| 5-9-10 d2 (p. 370) | the same alter-course instruction for widely spaced parallels; phraseology "…TURN (left/right) IMMEDIATELY HEADING (degrees), CLIMB AND MAINTAIN (altitude)" |
| AIM 5-4-16 c (p. 439) | "An ATC directed "breakout" is defined as a vector off the final approach course of a threatened aircraft in response to another aircraft penetrating the NTZ." |
| **AIM 5-4-16 g7(a)** (p. 444) | "Prior to PRM simultaneous close parallel approaches, most ATC−directed breakouts were the result of two aircraft in−trail on the same final approach course getting too close together." |
| 5-6-3 NOTE (p. 338) | "ATC assumes responsibility for terrain and obstacle avoidance when IFR aircraft are below the minimum IFR altitude … or if issued go-around instructions, except after conducting a visual approach." |
| 3-6-4 a (p. 166) | Safety-logic warning on an airborne arrival: "…the controller must issue go-around instructions." |
| CAP 493 S2 Ch 1 §19.5 (UK, p. 179) | "A landing aircraft, which is considered by a controller to be dangerously positioned on final approach, shall be instructed to carry out a missed approach." |

Searched for in 7110.65BB and not found: "S-turn" / "S−TURN", "DISCONTINUE (approach)", and any paragraph about compression
on final other than 5-7-1 a3(a) (§7).

## 5. Minimum spacing on final: pointer only

The values are in `../arrival_separation/README.md`: §2.1 same runway (3-10-3), §2.2 radar minima on final: 3 NM, and
2.5 NM within 10 NM of the runway (5-5-4 a, b, j), §2.3–2.4 wake minima (5-5-4 g, h, TBL 5-5-1/5-5-2), §2.6–2.7 parallels,
§3 the ICAO and RECAT-EU counterparts. They are not re-derived here.

## 6. Stabilized approach: the pilot side

| source | quote |
|---|---|
| **AC 120-71B** §1.3 (PDF p. 7) | "The stabilized approach criteria has been removed from this AC and can be found in AC 91-79A, Mitigating the Risks of a Runway Overrun Upon Landing (include Chg 1)." |
| AC 91-79B §1.4 (PDF p. 4) | "AC 91-79A, Mitigating the Risks of a Runway Overrun Upon Landing, dated September 17, 2014, is canceled." |
| **AC 91-79B §5.2.1** (PDF p. 34) | "Deviations in airspeed, altitude, descent rate, glideslope, runway aim point, and localizer control place pilots in a position where recovery to the desired flight path is unlikely." |
| AC 91-79B §5.2.1 (cont.) | "It is the pilot's responsibility to inform ATC when compliance with an instruction will result in an unstabilized approach due to speed or descent rate." |
| AC 91-79B §5.2.2 | "The recommended approach reference landing airspeed (Vref), plus wind and gust additives, should be maintained until 50 ft over the runway threshold." |
| **FSF ALAR BN 7.1** p. 1 | "The following minimum stabilization heights are recommended…: 1,000 feet above airport elevation in instrument meteorological conditions (IMC); or, 500 feet above airport elevation in visual meteorological conditions (VMC)." |
| FSF BN 7.1 p. 1 | "Any time an approach is not stabilized at the minimum stabilization height or becomes unstabilized below the minimum stabilization height, a go-around should be conducted." |
| **FSF BN 7.1 p. 2**, "Recommended Elements" | "3. The aircraft speed is not more than VREF + 20 kt indicated airspeed and not less than VREF;" "4. …correct landing configuration;" "5. Sink rate is no greater than 1,000 fpm…" |
| FSF BN 7.1 p. 2, item 8 | "…instrument landing system (ILS) approaches must be flown within one dot of the glideslope and localizer…" |
| FSF BN 7.1 p. 2 | "An approach that becomes unstabilized below 1,000 ft above airport elevation in IMC or below 500 ft above airport elevation in VMC requires an immediate go-around." |
| FSF BN 7.1 p. 2, factors | "ATC instructions that result in flying too high/too fast during the initial approach;" and "…accepting requests from ATC to fly higher/faster or to fly shorter routings than desired;" |
| FSF BN 7.1 p. 1, note | A stabilized approach "…does not preclude flying a delayed-flaps approach (also referred to as a decelerated approach) to comply with ATC instructions." |
| ICAO RASG-APAC model AC, App. 2 (PDF p. 32) | "Flight should be stabilized by 1000' HAA in instrument meteorological conditions (IMC), and by 500' HAA in visual meteorological conditions (VMC). An approach that becomes unstabilized below the altitudes shown here requires an immediate go-around." |
| RASG-APAC App. 2 c | "…The airplane speed is within the acceptable range specified in the approved operating manual used by the pilot." (no knot value) |
| **AFH 3C ch. 16** (PDF p. 21) | "The airplane should be in the landing configuration by 1,000 feet AGL…" / "Indicated airspeed should be between zero and 10 knots above the target airspeed by 500 feet AGL." |
| AFH 3C ch. 16 (PDF p. 22) | "Every approach should be evaluated at 500 feet. In a typical jet airplane, this is approximately 1 minute from touchdown. If the approach is not stabilized at that height, a go-around should be initiated." |
| EU 965/2012 Annex I (109) (PDF p. 34) | "'stabilised approach (SAp)' means an approach that is flown in a controlled and appropriate manner in terms of configuration, energy and control of the flight path from a pre-determined point or altitude/height down to a point 50 ft above the threshold…" |
| EU 965/2012 CAT.OP.MPA.115 (a) (PDF p. 148) | "All approach operations shall be flown as stabilised approach operations unless otherwise approved by the competent authority for a particular approach to a particular runway." |
| CAP 493 S1 Ch 12 §2.5 (UK) | the controller-side statement of the same gate; quoted in §2.3 |

## 7. Readings for the project

- **(reading) Where US speed control stops.** The limit is the FAF or 5 NM (9,260 m) from the runway, whichever is
  closer to the runway (5-7-1 b4). The AIM repeats it as "should not" (4-4-12 g). In the UK it is 4 NM (7,408 m) from the
  threshold (CAP 493 §2.5). The ICAO value (Doc 4444 4.6.3.7) was not read. `../arrival_separation/` §8 already notes
  that D92/D310 take 5 NM in every case, and that the FAF is the limit wherever it lies closer than 5 NM.
- **(reading) Speed control inside the limit is not "speed first, then something else": it is not assigned at all.**
  Before the limit, the text expects compression to be handled by slowing the follower or speeding up the leader
  (5-7-1 a3(a)). Inside it, the remaining controller tools named in the text are a go-around, a cancelled approach
  clearance, a vector off final with an altitude, and (parallel operations) a breakout. 5-9-11 requires instructions that
  "increase separation" once a go-around or termination has happened. A mask that keeps adjusting speed inside 5 NM
  (9,260 m) has no counterpart in the US or UK text.
- **(reading) Speed changes after the approach clearance.** The approach clearance cancels assigned speeds (5-7-1 d)
  unless restated (5-7-1 c). AIM 4-4-12 g says ATC may still issue speed adjustments after the clearance "to maintain
  separation between successive arrivals", up to the same FAF/5 NM limit. So the band between the approach clearance
  and the FAF/5 NM is where the text still permits speed for spacing.
- **(reading) Altitude after "established".** Every text assigns an altitude only "until established"; after that,
  published altitudes and the glideslope apply (4-8-1 b2, AIM 5-4-6 h1, 5-5-4 a3(b)). No text read assigns a new altitude
  to an aircraft established on final, except as part of a go-around, a cancelled approach clearance, a vector off the
  procedure (5-6-2 c1) or a breakout (5-9-7 e3). The UK text forbids any instruction that deviates the aircraft from its
  expected path in the final stages, except a go-around (CAP 493 §19C.1). No such general prohibition was found in
  7110.65BB.
- **(reading) Why late speed changes become go-arounds.** The pilot gates are 1,000 ft (304.8 m) above airport elevation
  in IMC and 500 ft (152.4 m) in VMC (FSF BN 7.1; RASG-APAC). The speed window is VREF to VREF + 20 kt (FSF), or
  0–10 kt above target by 500 ft (152.4 m) (AFH). On a 3° path, 1,000 ft (304.8 m) is about 3.1 NM (5.8 km) from
  touchdown. This is a geometric reading only: tan 3° × 5,800 m ≈ 304 m. So the FAF/5 NM (9,260 m) limit in 5-7-1 b4
  leaves the aircraft about 1.9 NM (3,444 m) to settle at its final approach speed before the IMC gate. That margin is a
  reading; no text states it.
- **(reading) S-turns and 360s.** 360/270 turns, extend downwind and short approach appear only in the **tower's**
  phraseology (3-8-1) and in the traffic pattern. No paragraph read applies them to an IFR aircraft established on the
  final approach course.

## 8. Not verified

1. **ICAO Doc 4444 text**, including 4.6.3.7 (speed control near the threshold), 4.6.3.x on intermediate/final approach
   speeds, any "20 kt" limit, the "minimum clean speed" definition, and the "final stages of approach" instruction ban.
   Only the paragraph numbers 4.6.1.5, 4.6.3.2 and 4.6.3.7 are confirmed (US AIP GEN 1.7). The task's "4 NM" is confirmed
   only in the UK CAP 493. The "20 kt" rule was found in no text read.
2. **SKYbrary** *Basic Controller Techniques: Speed Control* and *Unstabilised Approach: Inappropriate ATC Speed
   Instructions*: both answered with a JavaScript challenge page on 2026-11-16 (curl and WebFetch alike) and were not read.
   Search-result snippets were not used as quotes.
3. **Stabilization criteria in an FAA AC.** AC 120-71B (1/10/17) points to AC 91-79A, which AC 91-79B (8/28/23) cancels;
   91-79B gives no numeric gates (§5.2.1 only). AC 91-79A itself was not downloaded. Whether AC 120-71B has a later
   revision was not checked. The task's "+10/−5 kt" tolerance was **not found** in any source read: FSF gives
   VREF to VREF + 20 kt; the AFH gives 0 to +10 kt above target by 500 ft.
4. **An FAA paragraph on "compression on final"** other than 5-7-1 a3(a). Also any FAA text on **S-turns** for IFR
   arrivals, or the phrase **"discontinue approach"**. None was found in 7110.65BB (searched "S−TURN", "S-TURN",
   "DISCONTINUE", "ompress").
5. **An explicit FAA rule forbidding altitude assignment to an aircraft established on the final approach course.**
   None was found; §7 states only what the text says instead.
6. Facility directives and letters of agreement (e.g. TRACON speed or spacing practice on final) are not public and were
   not read.
7. JO 7210.3EE (facility orders) was not searched for final-approach spacing practice in this folder.

## Layout

| path | what |
|---|---|
| `README.md` | this file |
| `download.sh` | re-fetches the four new files; points to `../runway_assignment/download.sh` for 7110.65BB and the AIM |
| `papers/FAA_AC_120-71B.pdf` | AC 120-71B |
| `papers/FSF_ALAR_Briefing_Note_7.1_Stabilized_Approach_2009.pdf` | FSF ALAR BN 7.1 (SKYbrary bookshelf copy) |
| `papers/US_AIP_GEN_1.7_Differences_from_ICAO_Amdt1_eff2026-07-09.html`, `papers/US_AIP_index.html` | US AIP GEN 1.7 and the index page carrying the effective date |
| `papers/UK_CAA_CAP_493_MATS_Part_1_Ed12_eff2025-10-31.pdf` | CAP 493 Ed. 12 |

PDFs are git-ignored by the root `.gitignore` (`*.pdf`); the two HTML files are not.
