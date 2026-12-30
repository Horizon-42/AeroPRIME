# FAA Order 8260.58D — RNAV (GPS) initial and intermediate segments (primary text)

Source: FAA Order 8260.58D, *United States Standard for Performance Based Navigation (PBN) Instrument Procedure Design*,
01/15/2025. Pages 1-2 to 1-5 and 1-8 to 1-17 (section 1-2, Basic Criteria), 1-25 to 1-27 (section 1-3, Common
Criteria), 2-4 (TAA), 3-1 to 3-6 (section 3-1, RNAV (GPS) General Criteria), 3-24 and 3-27 to 3-29 (LPV X/Y OCS
widths), D-1 to D-2 (appendix D, PBN transition to ILS/GLS/LPV final). The PDF:
`docs/literature/roll_rate_and_turn_response/papers/FAA_Order_8260.58D.pdf` (main checkout; PDF page = order page
1-n + 4, 2-n + 37, 3-n + 50; D-1 = PDF page 187). Read for the procedure masks of the initial and intermediate
segments of an RNAV (GPS) approach with LPV minima. A-RNP and RNP AR are out of scope and quoted only where a
sentence carries both.

## Quoted text

### 1. Lateral protected area (width)

**1-2-1 a. Source directive.** "Order 8260.3, United States Standard for Terminal Instrument Procedures (TERPS),
applies unless otherwise specified by this directive." (p. 1-2)

**Table 1-2-1. Navigation Accuracy by NavSpec/Flight Phase** (p. 1-3), row "RNP APCH": Initial 1.00, Intermediate
1.00, Final "0.30 / 40m" (footnotes 4 and 5), Missed 1.00. Footnotes:
- 2. "STAR/Feeder/TAA, departure, initial, intermediate, and missed section 2. Beyond 30 NM from ARP the effective
  Cross Track Tolerance (XTT)/Along Track Tolerance (ATT) for the purpose of IFP design is 2.00."
- 3. "RNP APCH part A is enabled by GNSS and baro-VNAV and part B is enabled by SBAS."
- 4. "Part A only."
- 5. "Part B along-track performance is 40 meters; angular performance requirements apply to lateral."
(Footnote 2 is attached to "RNP APCH" and "A-RNP" in the NavSpec column.)

**1-2-5 b. Area dimensions.** "For IFP design purposes, the term Cross Track Tolerance (XTT) is the larger of basic
XTT and the effective XTT associated with a leg. The OEAs defined in this order are the minimum size OEAs authorized;
larger OEAs may be developed where operationally advantageous." (p. 1-4)

**1-2-5 b(2)(a) Cross-track tolerance (XTT).** "The XTT is used to determine the OEA lateral dimensions. The XTT is
derived from table 1-2-1 navigation accuracy for the defined NavSpec and flight phase. Primary area width is 2 × XTT
either side of course and secondary area width is 1 × XTT either side of the primary area, if applicable. The XTT for
A-RNP and RNP AR is the specified RNP value for the leg being evaluated. Reference to route width is often specified
as nautical mile values measured from secondary area edge across the primary area to the secondary edge at the other
side. For example, feeder widths may be referred to as “2-4-4-2.”" (p. 1-8)

**1-2-5 b(2)(b) Width changes.** "[…] For all other IFPs, OEA construction accommodates width changes at the
transition to the final approach mode and at the transition to or from the en route mode. See the applicable chapter
for width changes at the final approach transition. For the en route transition, legs that cross a point 30 NM from
Airport Reference Point (ARP), the OEA primary area width expands or tapers at a rate of 30 degrees relative to course
to the appropriate width (see figure 1-2-4 and figure 1-2-5). Calculate the total along-track distance required to
complete the transition using formula 1-2-5. Standard Terminal Arrival Route (STAR)/feeder and approach legs designed
to cross within 30 NM of the ARP more than once do not change to RNAV 1/RNP 1/A-RNP (terminal mode) until the 30 NM
limit is crossed for the last time. […]" (p. 1-8)

**1-2-5 b(2)(b)1.a Inbound.** "The secondary area tapers from en route mode width when the 30-NM point is crossed to
terminal mode width abeam the point the primary area is fully tapered. Leg width tapers regardless of fix location
within the tapering section unless a turn is associated with the fix. Delay OEA taper until the turn is complete and
normal OEA turn construction is possible." (p. 1-9)

Formula 1-2-5 (titled "RF Width Change Distance at 30 NM from ARP"): D = (2 × XTT_large − 2 × XTT_small) / tan(30).
Example: (2×2 − 2×1) / tan(30) ≈ 3.46. (p. 1-10)

**3-1-1. Applicability.** "This chapter applies to procedures covered by the RNP APCH NavSpec (LPV, LP, LNAV/VNAV, and
LNAV). It also applies to PBN legs that transition to an ILS or GLS final. […]" (p. 3-1)

**3-1-3. Initial.** "Construct initial segments as described in chapter 1 using one or more TF or RF legs. The NavSpec
is RNP APCH (initial flight phase with associated XTT of 1.00). Optional NavSpec may be A-RNP (initial flight phase
with associated XTT of 0.30) or RNP 0.3 for helicopters (initial flight phase with associated XTT of 0.30). Use an
effective XTT of 2.00 where applicable per table 1-2-1 footnote 2. Secondary areas apply, except for A-RNP. If the
initial segment NavSpec is A-RNP, that NavSpec must be continued throughout the transition until reaching the final
segment." (p. 3-1)

**3-1-4. Intermediate.** "Construct intermediate segments as described in chapter 1 using one or more TF or RF legs.
The NavSpec is RNP APCH (intermediate flight phase with associated XTT of 1.00). Optional NavSpec may be A-RNP
(intermediate flight phase with associated XTT of 0.30) or RNP 0.3 for helicopters (intermediate flight phase with
associated XTT of 0.30). Secondary areas apply, except for A-RNP. If the intermediate segment NavSpec is A-RNP, that
NavSpec must be continued until reaching the final segment. Paragraph 1-2-5.b(1)(d) applies except the ATT at the
PFAF is based on the applicable final approach navigation accuracy from table 1-2-1." (p. 3-1)

Reading (one line): RNP APCH initial/intermediate, XTT 1.00 → primary ±2 NM, secondary 1 NM each side (total
"1-2-2-1"); beyond 30 NM from the ARP effective XTT 2.00 → primary ±4 NM, secondary 2 NM.

**3-1-4 c. ILS/GLS/LPV.** "Apply appendix D for PBN transitions to ILS/GLS/LPV." (p. 3-2)

**3-1-4 d(2) LP and LPV/GLS.** "The intermediate segment primary area connects uniformly from ±2 XTT at a point 2 NM
prior to the PFAF to the primary boundary/X OCS outer boundary abeam the PFAF. The secondary boundary connects
uniformly from 1 XTT at a point 2 NM prior to the PFAF to the secondary/Y OCS outer boundary abeam the PFAF. When an RF
to an LPV/GLS PFAF is used, comply with appendix D and connect relative to the RF track." (p. 3-2; figure 3-1-2, p. 3-3)

**3-1-4 d(3) Turn at IF or start of aligned leg prior to PFAF.** "When the standard FB turn construction results in
boundaries outside the normal primary/secondary widths at the point 2 NM prior to the PFAF, the inside (turn side)
boundaries may be constructed as straight lines from the tangent points on the turning construction arcs to the
applicable final segment boundaries (see figure 3-1-3 and figure 3-1-4). Redesign if straight line connections result
in an area less than normal primary/secondary area width in the leg prior to PFAF." (p. 3-3)

**3-1-4 d(4) Offset construction**, Step 1: "Construct line A perpendicular to the intermediate course 2 NM prior to
the PFAF." Step 2: "Construct line B perpendicular to the intermediate course extended 1 NM past the PFAF." Step 3:
"Construct the inside turn boundaries by connecting the points of intersection of line A with the turn side
intermediate segment boundaries with the intersection of line B with the turn side final segment boundaries." Step
4.2 (LP and LPV/GLS): "Connect lines from the point of intersection of line A and the outside primary and secondary
intermediate segment boundaries to the final segment primary and secondary final segment lines at a point
perpendicular to the final course at the PFAF." (pp. 3-4 to 3-5)

**3-1-5 b.** "The final segment OEA primary and secondary boundaries follow the intermediate segment OEA primary and
secondary boundaries from ATT prior to the PFAF to the applicable taper connection point and includes offset
intermediate construction (see figure 3-1-1, figure 3-1-2, figure 3-1-3, figure 3-1-5, and figure 3-1-6)." (p. 3-6)

**Appendix D, 2 a(1) Establish a capture fix.** "Construct a TF leg aligned with the FAC that is common to all
intermediate segments. The start fix of this leg is designated the capture fix. Alternatively where operationally
necessary, the capture fix may be placed on or at the start of an RF leg. The preliminary location of the capture fix
may be less than 2 NM but no closer than 1 NM prior to the PFAF." (p. D-1)

**Appendix D, 2 a(2)(a) RNAV (GPS) construction (see chapter 3).** "The segment remains at full width until reaching
2 NM prior to the PFAF or the capture fix, whichever is closer to the PFAF. The primary and secondary boundaries abeam
this point taper uniformly (relative to path) to the X and Y OCS outer boundaries abeam the PFAF. The preceding leg
construction follows the tapering boundaries until reaching the appropriate ATT beyond the fix (see figure D-1 for RF
example)." (p. D-1)

**3-4-3. Area.** "The OEA originates 200 feet from LTP (helipoint/FHP for helicopter procedures) and extends to a point
40 meters beyond the PFAF. It is centered on the final approach course and expands uniformly from its origin to a point
50000 feet from the origin. Where the PFAF must be located more than 50200 feet from LTP (helipoint/FHP for helicopter
procedures), the OEA continues linearly (boundaries parallel to course centerline) beyond that point (see figure
3-4-2)." (p. 3-24)

**3-4-4 e(1) X OCS width.** "The perpendicular distance from the course centerline to the outer boundary of the X OCS
is 700 feet at the origin and expands uniformly to 6076 feet at a point 50200 feet from LTP/FTP. Calculate the
perpendicular distance from the course centerline to the X surface boundary using formula 3-4-7." (pp. 3-27 to 3-28)
Formula 3-4-7: X_boundary = 0.10752 × d_LTP + 678.496 (feet; 200 feet ≤ d_LTP ≤ 50200 feet).

**3-4-4 f(1) Y OCS width.** "The perpendicular distance from the course centerline to the outer boundary of the Y OCS
is 1000 feet at the origin and expands uniformly to 8576 feet at a point 50200 feet from LTP/FTP. Calculate the
perpendicular distance from the course centerline to the Y surface boundary using formula 3-4-9." (pp. 3-28 to 3-29)
Formula 3-4-9: Y_boundary = 0.15152 × d_LTP + 969.696 (feet; 200 feet ≤ d_LTP ≤ 50200 feet).

Reading (one line): for LPV the intermediate tapers linearly (along the path) from ±2 NM / ±3 NM at the later of
"2 NM before the PFAF" and the capture fix to X_boundary(d_PFAF) / Y_boundary(d_PFAF) abeam the PFAF.

### 2. Turns at fly-by fixes; maximum turn angles

**1-2-5 a(3) Alignment.** "The alignment tolerance is ± 0.03 degrees of all course differentials. The alignment
restriction between Track-to-Fix (TF) and Radius-to-Fix (RF) legs is no course change exceeding alignment tolerance.
Otherwise, the general alignment restriction at or above Flight Level (FL) 195 is limited to a maximum course change of
70 degrees, while below FL 195 is 90 degrees; however, specific requirements stated in a segment’s chapter/section take
precedence. […]" (p. 1-4)

**1-2-5 c. Turn parameters.** "For OEA construction, a turn is indicated when the course change exceeds the alignment
tolerance of 0.03 degrees (see paragraph 1-2-5.a(3))." (p. 1-11)

**1-2-5 c(1)(a)2. Intermediate and initial approach segments.** "The vertical path is 250 ft/NM [Category (CAT) A-E]
or 400 ft/NM (COPTER). Determine the projected altitude by calculating the vertical path rise fix-to-fix from the start
point/altitude to the turn fix. For the first leg, the start point is the PFAF at the specified PFAF altitude. For
subsequent legs, start at the end fix of the preceding leg at the assumed fix altitude." (p. 1-12)

**1-2-5 c(1)(c) Determine assumed altitude.** "The assumed altitude used for turn construction is: 1. The higher of the
projected altitude and any published minimum or mandatory altitude. 2. The lower of the projected altitude and any
maximum altitude, to include the overall maximum altitude applicable to the flight phase (e.g., missed approach
clearance limit altitude). […]" (p. 1-13)

**Table 1-2-2. Indicated Airspeeds (KIAS)** (p. 1-14), row "En route, STAR/Feeder/TAA, Initial, Intermediate", below
10000 feet MSL: Copter 150, A 150, B 180, C 250, D 250 (footnote 1: "Consider using 265 KIAS where heavy aircraft
routinely exceed 250 KIAS under 14 CFR § 91.117."), E 310. At or above 10000 feet MSL: 150, 180, 250, 300, 300, 350.

Formula 1-2-7 (true airspeed): V_KTAS = V_KIAS × 171233 × sqrt(303 − 0.00198 × alt) / (288 − 0.00198 × alt)^2.628.
(p. 1-14)

**1-2-5 c(3) Maximum bank angle** (pp. 1-14 to 1-15). "(a) Bank limited turns [assumed altitude at turn point/fix <
500 feet above airport elevation (rounded to the nearest foot)]: 3 degrees." "(b) Low altitude transition turns
(assumed altitude at turn point/fix from 500 feet above airport elevation (rounded to the nearest foot) up to and
including FL 195 […]: 1. XTT of the leg being constructed ≥ 1.00: 25.49 degrees 2. XTT of the leg being constructed <
1.00: TF turn 20 degrees, RF turn 25.49 degrees […]" "(d) FB turns only: The lesser of one-half the track change (five
degrees minimum) or the applicable low/high altitude transition bank angle. Where operationally beneficial (e.g., to
reduce leg length) an exception to the one-half track change rule is authorized at a fix when the XTT for the outbound
leg is not less than 1.00, a succeeding turn fix uses the applicable low/high altitude transition bank angle, and/or
the succeeding leg meets minimum length requirements."

Formula 1-2-8 (assumed tailwind): V_KTW = 0.00198 × alt + 47; "If alt – aptelev ≤ 2000, VKTW = 30". (p. 1-15)
Formula 1-2-9 (groundspeed), alt ≤ FL 195: V_ground = lesser of 500 or V_KTAS + V_KTW. (p. 1-16)
Formula 1-2-10 (turn radius, NM): R = V_ground² / (tan(φ) × 68625.4), φ the designed bank angle; "For FB turns, if
resulting DTA > 20 NM, then: R = 20 / tan(β × 0.5)". (p. 1-16)
Formula 1-2-1 (distance of turn anticipation): DTA = R × tan(β / 2), β the heading change in degrees. (p. 1-5)

**1-2-5 d. Turn construction.** "When an RNP change is necessary, the construction of the OEA is accomplished using
the RNP value of the leg being evaluated extended into the subsequent leg […]." (p. 1-17)

**1-2-5 d(1) Turns at FB fixes (see figure 1-2-7).** "The following steps detail the construction of the minimum OEA
adjacent to a single FB turn fix. The centerlines and/or the lateral boundaries may need to be temporarily extended to
achieve tangency with the turn arcs. To complete the OEA for a leg, apply the appropriate construction criteria for
the remaining fix in the leg and then truncate and/or connect the components such that the most adverse boundary is
created. […] An OEA larger than the minimum is acceptable where connecting boundary lines becomes problematic due to
turns and leg lengths. Leg lengths must comply with paragraph 1-2-5.b(1).
(a) Step 1. Establish a line through the turn fix that bisects the turn angle. With the origin on the bisector line,
scribe an arc that is tangent to the inbound and outbound centerlines using a radius equal to R.
(b) Step 2. Primary area inner boundary. With the origin on the bisector line, scribe an arc that is tangent to the
inner primary boundaries of the two legs using a radius equal to R + XTT.
(c) Step 3. Secondary area inner boundary (if applicable). Using the origin from Step 2, scribe an arc that is tangent
to the inner secondary boundaries of the two legs using a radius equal to R.
(d) Step 4. Primary area outer boundary. Centered on the turn fix, scribe the primary area outer boundary arc using a
radius equal to 2 × XTT.
(e) Step 5. Secondary area outer boundary (if applicable). Centered on the turn fix, scribe the secondary area outer
boundary arc using a radius equal to 3 × XTT." (p. 1-17)

**1-3-1 c. ATC turns to join initial and intermediate segments.** "The first leg of an initial and the first leg of an
intermediate segment must be a TF that accommodates a 90-degree intercept angle. Use standard turn parameters at the
start fix, except a 25-degree bank angle applies. Where a shorter leg is needed, reduce airspeed in increments of not
less than five KIAS until the desired length is achieved (see table 1-2-2)." (p. 1-25)

**1-3-1 d(1) Configuration.** "The default design incorporates a basic T configuration. (a) Basic T. Two TF leg
initial segments intercept the intermediate segment at 90-degree angles. (b) Course reversal. Basic T configurations
normally include a HILPT course reversal initial established at a fix designated as an Intermediate Fix (IF)/Initial
Approach Fix (IAF). (c) Modified T. Where not practical (e.g., maximum DG exceeded) one or both of the T segments
and/or the course reversal may be eliminated." (p. 1-25)

**1-3-1 e. Intermediate approach segment.** "Intermediate approach segments consist of one or more TF or RF legs.
Standard length and alignment rules apply (see paragraph 1-2-5) except as follows for the leg ending at the PFAF (the
last leg): (1) Alignment. Use the smallest amount of course change necessary. No course change is default." (p. 1-26)

**3-1-4 b. Alignment (maximum course change at the PFAF).** "Offset alignment is only authorized when the PFAF is a FB
fix. (1) LNAV and LP. Align the intermediate course within 30 degrees of the final approach course. (2) LNAV/VNAV.
Align the intermediate course within 15 degrees of the final approach course." (p. 3-1) — for LPV, 3-1-4 c refers to
appendix D, whose capture leg is "a TF leg aligned with the FAC" (appendix D 2 a(1), quoted above).

**2-4-2 (TAA) a(1) and b.** "Use TF legs (FB fixes only) in a basic or modified T configuration only (see paragraph
1-3-1.d)." "Establish a single dual purpose IF/IAF using TF (FB fixes only) aligned with the Final Approach Segment
(FAS)." (p. 2-4; applies when a TAA is established)

### 3. Minimum altitude and ROC

**1-3-1 b. Secondary area (when applicable).** "Obstacles located in secondary areas are subject to less obstacle
clearance than those contained in the primary area. Unless otherwise specified, calculate the secondary Required
Obstacle Clearance (ROC) using formula 1-3-2. […]" (p. 1-24)
Formula 1-3-2: ROC_secondary = (ROC_min + adj) × (1 − d_primary / w_s) + RASS, where "ROCmin = min. secondary ROC
(feet) at primary boundary (see Order 8260.3, chapter 2)", d_primary the distance from the primary boundary to the
obstacle (0 if not in secondary), w_s the secondary area width. Example: (250 + 74.32) × (1 − 405.86 / 1822.83) +
91.69 ≈ 343.80 feet. (p. 1-25)

**1-3-1 e(2) Length** (stepdown part). "If the intermediate segment exceeds 15 NM and requires a stepdown fix,
increase the segment ROC for the segment preceding (as flown) the stepdown fix by five foot per tenth of a track mile
between the stepdown fix and the final approach fix. The intermediate segment ROC based on this additive need not
exceed 1000 ft. The maximum distance from the stepdown fix to the final approach fix is 15 NM." (p. 1-27)

**1-3-1 d(2)(a) Arrival holding.** "[…] The published holding altitude must be at or above the IAF altitude." (p. 1-26)
**1-3-1 d(2)(b) Hold-In-Lieu-of-Procedure Turn.** "Ideally, establish the minimum holding altitude at the minimum IF fix
altitude. In any case, the published holding altitude must result in a suitable descent gradient in the intermediate
segment. […]" (p. 1-26)

**1-3-1 f(2)(c)2. PFAF location.** "To determine the PFAF location, calculate the distance from the LTP/FTP
(straight-in aligned procedures) or MAP (circling aligned procedures) to the point the GPA/VDA or design angle
intercepts the intermediate segment altitude (see formula 1-3-3). For straight-in procedures the beginning altitude is
LTP/FTP + TCH. […]" (p. 1-28)

**Appendix D, 2 b. Step 2.** "Specify a mandatory altitude at the capture fix which results in as close to a
two-degree descent angle as operationally possible (see formula D-2). Where the descent angle is greater than two
degrees, lengthen the segment and/or alter the preceding segment to provide a lower fix altitude." (p. D-2)
Formula D-2: Capture_θ = atan((Capture_alt − PFAF_alt) / Capture_length) (feet). Example: atan((2300 − 2000) /
8754.28) ≈ 1.96°.

**1-3-1 a. Descent gradient.** "The applicable section of Order 8260.3, chapter 2 applies, except use formula 1-3-1 to
calculate descent gradient." Formula 1-3-1: DG = ln((r + alt_b) / (r + alt_e)) × r / D (ft/NM, D in NM). (p. 1-24)

### 4. Segment length

**1-2-5 b(1)(a) Minimum length (fix-to-fix).** "Generally, minimum leg length is the lesser of 2 × XTT or 1 Nautical
Mile (NM), but where applicable may also be no less than; 1. The sum of the Distance of Turn Anticipation (DTA) for
each Fly-by (FB) turn (see formula 1-2-1). Note: Not applicable for FB turns of 10 degrees or less." (pp. 1-4 to 1-5)

**1-2-5 b(1)(c) Maximum length (fix-to-fix).** "Maximum Standard Instrument Approach Procedure (SIAP) segment length is
as specified in Order 8260.3, chapter 2. In no case should the length of any PBN leg exceed 500 NM." (p. 1-6)

**1-3-1 d. Initial approach segment.** "Initial approach segments consist of one or more TF or RF legs or a
Hold-In-Lieu-of-Procedure Turn (HILPT). Standard length and alignment applies (see paragraph 1-2-5). In some cases,
initial segments are optional (see Order 8260.3, paragraph 2-4-1)." (p. 1-25)

**1-3-1 e(2) Length.** "For PBN SIAPs, intermediate segment length is independent of the amount of turn at the IF. The
default length for CAT A/B is 3 NM. The default length for CAT C/D is 5 NM. The minimum length is as specified in
paragraph 1-2-5.b(1). The intermediate segment length may not be greater than 15 NM unless the nominal track of the
entire segment is within 15 NM of the ARP. […]" (p. 1-27)

**2-4-2 a(2) (TAA initial).** "Maximum segment length is 15 NM." (p. 2-4)

## Not found / ambiguous

- **Initial and intermediate primary ROC values** (e.g. 1000 ft initial, 500 ft intermediate) are NOT in 8260.58D: it
  defers to Order 8260.3 chapter 2 (1-2-1 a; formula 1-3-2's "ROCmin … see Order 8260.3, chapter 2"). The only ROC
  number for these segments here is the stepdown additive of 1-3-1 e(2) (cap 1000 ft) and the worked example's 250 ft
  secondary ROC_min.
- **What part of a segment a published fix altitude applies to** (the segment after the fix or before it), and the
  definition of a segment's published minimum altitude: not stated in 8260.58D. The only related text is 1-3-1 e(2)
  ("the segment preceding (as flown) the stepdown fix") and the design-side "assumed altitude" of 1-2-5 c(1)(c). The
  pilot-side meaning is in 14 CFR 91.175 / AIM / Order 8260.3, not read here.
- **Maximum turn angle at the IAF and at the IF** for RNP APCH: no segment-specific value found; only the general
  1-2-5 a(3) limit (90 degrees below FL 195) and the 90-degree basic-T intercept (1-3-1 c, d(1)). 1-3-1 e(2) says the
  intermediate length "is independent of the amount of turn at the IF"; Order 8260.3 chapter 2 may hold more (not read).
- **Maximum course change at an LPV PFAF**: 3-1-4 b gives 30 degrees (LNAV, LP) and 15 degrees (LNAV/VNAV) only; LPV is
  sent to appendix D, which gives no angle but requires the capture leg (1–2 NM before the PFAF) to be a TF aligned with
  the FAC. Reading: zero course change at the LPV PFAF — stated by construction, not as a number.
- **Maximum initial segment length** for a non-TAA RNAV (GPS) approach: not stated in 8260.58D (1-2-5 b(1)(c) defers to
  Order 8260.3 chapter 2); 15 NM is stated only for TAA initial segments (2-4-2 a(2)).
- **Minimum intermediate length for LPV**: beyond 1-2-5 b(1)(a), appendix D formula D-4 gives a minimum capture-leg
  length from a high-temperature check (not quoted in full; pp. D-2 to D-3).
- **"RNAV (GNSS)" as a NavSpec name** does not occur; the order names the approach NavSpec "RNP APCH" (part A GNSS +
  baro-VNAV, part B SBAS, table 1-2-1 footnote 3), and chapter 3 is "RNAV (GPS) Approach".
- **Width change from 2.00 to 1.00 XTT at 30 NM** inside an approach: 1-2-5 b(2)(b) is written for the en route
  transition; table 1-2-1 footnote 2 extends the effective XTT 2.00 beyond 30 NM to initial and intermediate. Which
  taper applies to an initial leg crossing 30 NM is read from these two together, not stated for initials by name.
