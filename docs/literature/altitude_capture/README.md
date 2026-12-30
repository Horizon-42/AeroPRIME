# Altitude capture (ALT* / ALT ACQ): sources for the level-off manoeuvre

Collected 2026-12-06 for the executor's level-off model. Two questions:

1. the normal-acceleration increment Δn used during the capture manoeuvre;
2. the law near the target (vertical speed proportional to altitude error, its time constant or gain), or the
   capture start criterion.

Conversions: g = 9.80665 m/s²; 1 ft = 0.3048 m; 1 ft/min = 0.00508 m/s.

Files in this folder (all read; patents read as text on Google Patents, the scanned USPTO PDF kept here):

| File | Source |
|---|---|
| `AC_25_1329-1C.pdf` | FAA AC 25.1329-1C |
| `SESAR_Sol105-5_Enhanced_ACAS_SPR-TCAP.pdf` | SESAR 04.08.02 D04 (DSNA, Airbus) |
| `SESAR_Sol105-3_Enhanced_ACAS_VALR-TCAP.pdf` | SESAR 04.08.02 D03 (DSNA, Airbus) |
| `FSF_ASW_feb11_p13-15.pdf` | Flight Safety Foundation, AeroSafety World, Feb 2011 |
| `NASA_CR-178285_TECS_B737_flight_test.pdf` | NASA CR-178285 (Boeing, TECS) |
| `BADA_3.8_User_Manual.pdf` | EUROCONTROL BADA 3.8 user manual |
| `patent_US4377848_altitude_capture_mode.pdf` | Sperry, US 4,377,848 |
| `patent_US4609988_prediction_capture_preselected_altitude.pdf` | Sperry, US 4,609,988 |
| `patent_US4862372_Boeing_nonlinear_altitude_gain.pdf` | Boeing, US 4,862,372 |
| `patent_US5117362_path_capture_forcing_function.pdf` | Honeywell, US 5,117,362 |
| `patent_US4114842_acceleration_limited_altitude_capture.pdf` | Sperry, US 4,114,842 |

---

## 1. FAA AC 25.1329-1C — Approval of Flight Guidance Systems (certification guidance)

FAA, Advisory Circular 25.1329-1C, 27 Oct 2014.
<https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_25_1329-1C.pdf>

§64.g(2)(d), printed p. 48:
> "(d) Capturing selected altitude. The Altitude Capture mode should smoothly capture the selected altitude, using an
> acceptable acceleration limit and pitch attitude with consideration for occupant comfort."

§64.g(2)(e), p. 48:
> "(e) Minimizing acceleration overshoot. The acceleration limit may, under certain conditions, result in an
> overshoot. To minimize the altitude overshoot, the normal acceleration limit may be increased, consistent with
> occupant safety."

§64.h(1)(a)2 (Altitude Hold entered while climbing/descending), p. 49:
> "... the FGS should immediately initiate a pitch change to arrest the climb or descent and maintain the altitude
> when level flight (for example, less than 200 feet per minute) is reached. The intensity of the leveling maneuver
> should be consistent with occupant comfort and safety."

Context only, not a capture value (pilot recovery after a failure, §100.b "Validation elements", (5)(b) "Minimum autopilot use height", p. 79):
> "An incremental normal acceleration in the order of 0.5 g is considered the maximum for this type of maneuver."

**Value: none for the capture.** The AC requires a normal-acceleration limit for occupant comfort but gives no number
and no capture law. "Level flight" example: < 200 ft/min = 1.02 m/s. Recovery manoeuvre ceiling 0.5 g = 4.9 m/s²
(upper bound, not a comfort value).

CS-25 / AMC 25.1329 (EASA) was not downloaded: AMC 25.1329 is harmonised with this AC; no number expected there.

---

## 2. SESAR 04.08.02 D04 — Safety and Performance Requirements for new possible altitude capture laws (DSNA + Airbus)

SESAR JU, Project 04.08.02 "Evolution of airborne safety nets", Deliverable D04, Edition 00.01.00 (TCAP, the Airbus
TCAS Alert Prevention capture law).
<https://www.sesarju.eu/sites/default/files/documents/solution/Sol105%205%20Enhanced%20ACAS_SPR-TCAP.pdf>

REQ-04.08.02-SPR-TCAP.0019, p. 25 of 41:
> "The targeted load factor for the new altitude capture law control law shall not be less than 0.15 g."
> "Rationale: Choosing such a value higher than the usual 0.05 g aims at reaching faster the targeted own vertical
> speed for a better RA prevention performance."

p. 22 of 41 (and p. 23, p. 37):
> "... minimizing the increase of the time to capture the selected flight level when compared to an usual capture law
> with a 0.05 g acceleration."

Annex example, p. 39 of 41:
> "Own is performing an altitude capture at around 0.05 g when a TA arises. The new altitude capture law control law
> reduces immediately the rate of descent and parabola is shortcut with an authority of 0.15g."

Availability threshold formula, REQ-...TCAP.0009, p. 18 of 41 (shows the usual capture modelled as a 0.05 g
parabola):
> "DZavail = sign(ZAC-ZTGT) Max( 2000ft; TTA |Vz| + (0.05 g/2) (60 /0.3048)² TTA² )"

**Value: the usual (non-TCAP) capture ≈ 0.05 g = 0.49 m/s², flown as a parabola (constant vertical
acceleration).** TCAP (rate reduction on a TCAS TA) uses 0.15 g = 1.47 m/s²; 0.3 g gave no benefit.

## 3. SESAR 04.08.02 D03 — VR-TCAP Validation report for new possible altitude capture laws

SESAR JU, Project 04.08.02, Deliverable D03, Edition 00.01.01.
<https://www.sesarju.eu/sites/default/files/documents/solution/Sol105%203%20Enhanced%20ACAS_VALR-TCAP.pdf>

§2.3.1, p. 15 of 105:
> "AltCapt chooses a vertical rate depending on the relative altitude to the selected flight level and on the vertical
> rate at the time of the TA and it reduces the vertical rate to the chosen value with an acceleration of 0.15 g in
> absolute value." "AltCapt always ensures that the vertical rate is not higher than 1500 fpm in the last 2000 ft
> before the selected flight level."

§2.3.4, p. 16 of 105:
> "In the basis, the acceleration for the reduction of the vertical rate is 0.15 g. In option 3, the acceleration is
> reinforced to 0.3 g ... It can be pointed out that such acceleration is greater than the standard acceleration
> required by a pilot to meet an RA."

**Value:** 0.15 g = 1.47 m/s² (TCAP only); 1500 ft/min = 7.62 m/s in the last 2000 ft = 610 m (TCAP).

## 4. Flight Safety Foundation — "Softening Level-Offs" (Airbus test pilot, secondary)

W. Rosenkrans, AeroSafety World, Feb 2011, pp. 13–15 (quoting Christophe Cail, Airbus).
<https://flightsafety.org/asw/feb11/asw_feb11_p13-15.pdf>

> "[In ALT* TCAP] control law, one or several vertical speed targets [are computed,] and the airplane will go from one
> [speed target] to another with a load factor of 0.15 g [i.e., 15 percent of ...]. At the end of the capture, [this
> mode] reverts to the normal ALT* parabola [trajectory profile] at 0.5 g."

**Value:** confirms the normal Airbus ALT* is a *parabola* (constant vertical acceleration). The "0.5 g" conflicts
with the SESAR deliverable's "usual 0.05 g" written with Airbus; read as a transcription error for 0.05 g (my
reading). Low weight for the number; secondary journalism.

---

## 5. NASA CR-178285 — NASA B737 Flight Test Results of the Total Energy Control System (Boeing)

K. R. Bruce, Boeing Commercial Airplane Co., NASA CR-178285, January 1987 (contract NAS1-17509; TSRV B737 at Langley).
<https://ntrs.nasa.gov/api/citations/19870017485/downloads/19870017485.pdf>

§5.0, p. 7:
> "For control of altitude and glideslope, outer loop control is added to generate the normalized γc signals and
> provide exponential capture of the desired altitude or glideslope. All inputs, except for the velocity vector control
> wheel steering mode (VEL-CWS) and go-around mode (GA), are rate limited to provided 0.1g maximum normal acceleration
> during maneuvers."

**Value:** maximum Δn = 0.1 g = 0.98 m/s²; the law is exponential (γ command ∝ altitude error → ḣ ∝ Δh), with a rate
limit on the command. The altitude-loop gain (time constant) is not stated in the text.

## 6. EUROCONTROL BADA 3.8 User Manual (trajectory-model limit, not an autopilot law)

A. Nuic, User Manual for the Base of Aircraft Data (BADA) Revision 3.8, EEC Technical/Scientific Report No. 2010-003,
April 2010. <https://www.eurocontrol.int/sites/default/files/library/007_BADA_User_Manual.pdf>

§5.2 "Maximum acceleration", p. 33:
> "Maximum acceleration parameters are used to limit the increment in TAS (longitudinal) or ROCD (normal)."
> "an, max (civ)  maximum normal acceleration for civil flights  5.0 [fps²]"
> "normal acceleration: γk − γk−1 ≤ an max (civ) Δt / V" (5.2-2)

**Value:** 5 ft/s² = 1.52 m/s² ≈ 0.155 g — a model ceiling on flight-path-angle change used for all manoeuvres, not a
level-off comfort value. No level-off law in BADA 3.

---

## 7. Patents (manufacturer designs; examples, not a type's certified values)

### 7a. US 4,377,848 — Altitude capture mode for aircraft automatic flight control system (Sperry)

Flannigan, Emfinger, Elliott; filed 16 Oct 1980, granted 22 Mar 1983. Read at
<https://patents.google.com/patent/US4377848A/en> (PDF from USPTO here).

> "This circular flight path will produce a 0.05 g normal acceleration force on the aircraft"
> "a signal proportional to the basic circular capture control law, kg he + ½ḣ²"
> "For example, for kg = 1.61, a 0.05 g maneuver will result."
> "the high g maneuver bias producing for example a 0.09 g or 0.1 g maneuver" (used when the normal capture would
> overshoot) / "the low g maneuver bias producing for example a 0.05 g maneuver"
> capture logic thresholds: "at less than a predetermined altitude error, e.g. 750 feet"; "say 20 feet".

**Value:** normal 0.05 g = 0.49 m/s² (kg = 1.61 ft/s² = 0.49 m/s²); a late capture 0.09–0.1 g = 0.88–0.98 m/s².
Start criterion (constant acceleration, circular ≈ parabolic path): capture when |he| = ḣ² / (2 a), a = 0.49 m/s².

### 7b. US 4,609,988 — Automatic prediction and capture of a preselected altitude for aircraft (Sperry)

T. L. Zweifel; filed 17 Mar 1983, granted 2 Sep 1986. <https://patents.google.com/patent/US4609988A/en>

> "In the Miller system, altitude capture commences when the term (he − Kḣa) reaches a null value"
> "by maintaining (he − Kḣa) near zero, an asymptotic flight path to the preselected altitude results."
> "The value of the constant K defines the time constant or duration of the capture maneuver"
> "i.e., an exponential path if K remains constant or circular if proportional to ḣa."
> "It can be shown that the maximum g's pulled during the capture are related to ḣa as follows:" (6) "ḣa = Δg(32.17)"
> → "−ḣa + KΔg(32.17) = 0" "Thus, a desired maximum g to be commanded will define a value of K for any altitude rate at
> capture initiation." "the initial value of K is a predetermined high value, for example, 45 seconds."

**Law:** the conventional capture law is ḣ_cmd = Δh / K (first-order, time constant K); started when Δh = K·ḣ.
The patent ties K to the peak acceleration: **K = ḣ₀ / (Δn·g)** (ḣ₀ the rate at capture start). No typical Δn given;
45 s is an initial value of the scheduling, not a typical τ.

### 7c. US 4,862,372 — Apparatus and methods for generating aircraft control commands using nonlinear feedback gain (Boeing)

L. R. Appleford, Boeing; filed 26 Nov 1985, granted 29 Aug 1989; preferred embodiment "the Sperry autopilot is
utilized aboard a Boeing 737 aircraft". <https://patents.google.com/patent/US4862372A/en>

> "altitude rate commands are generated in accordance with the equation ḣcmd = ḣpath + kh Δh"
> "kh is an altitude error gain which is a nonlinear inverse function of altitude rate error"
> "a selected minimum value of feedback gain, which in the preferred embodiment is a value of 0.06"
> "kmax = 0.14 and k1 = 0.001"; "kmax constitutes a maximum gain which is preferably equal to a tracking gain of the
> altitude hold function"
> "reduces that ḣcmd if the resulting acceleration value will exceed 1 g ± 0.1 g"; example "Δh = 288 feet at capture".

**Value:** Δn limit ±0.1 g = ±0.98 m/s². kh = 0.06 … 0.14; units not stated. Read as s⁻¹ (ḣ in ft/s per ft of
error — my reading, consistent with 288 ft × 0.06 = 17 ft/s ≈ 1000 ft/min at capture) → **τ = 1/kh ≈ 7–17 s**, the
lower end (7 s) equal to the altitude-hold tracking gain.

### 7d. US 5,117,362 — Path capture forcing function generator for aircraft vertical axis control (Honeywell)

R. D. Peckham, M. R. Kelley; filed 15 Dec 1989, granted 26 May 1992. <https://patents.google.com/patent/US5117362A/en>

> "the capture start point is defined as the altitude at which a constant normal acceleration maneuver ..."
> "an upper limit gu which may be equal to 3.22 ft/sec² (0.1 g)" / "a lower limit gl which may be equal to 1.0 ft/sec²
> (0.031 g)"; the required acceleration is "the absolute value of the altitude rate squared divided by twice the
> altitude [error]".

**Value:** constant-acceleration capture, a = ḣ² / (2 Δh) clamped to 0.031 … 0.1 g = 0.30 … 0.98 m/s².

### 7e. US 4,114,842 — Acceleration limited preselect altitude capture and control (Sperry)

Hofferber, Parker; filed 28 Mar 1977, granted 19 Sep 1978. <https://patents.google.com/patent/US4114842A/en>

> capture window "he − Kḣ = 0" ("K ... a predetermined proportionality constant", no value)
> "The threshold of detector 17 is arbitrarily adjusted to permit a predetermined normal acceleration of say
> 6.4 ft./sec.²"

**Value:** acceleration limit example 6.4 ft/s² = 1.95 m/s² ≈ 0.2 g (an early design limit, high for comfort).

---

## Not found (primary text with a number)

- Boeing / Airbus FCOM or FCTM: no public primary text with the ALT* / ALT ACQ acceleration or gain. The SESAR D04
  (co-authored by Airbus) is the closest Airbus-sourced value ("usual 0.05 g").
- Textbooks (Stevens & Lewis, Roskam) were not accessible as primary PDFs; not quoted.
- AMC 25.1329 (EASA): not downloaded; harmonised with the FAA AC, which carries no number.
- NASA TP-2007-213475 (Hynes, Hardy, Sherry; hybrid longitudinal control, has an "acceleration limit logic" figure):
  the NTRS download (> 44 MB) broke off three times; not read, not kept. Candidate for a later read.

## Synthesis for the executor (my reading)

- Typical comfort capture: Δn ≈ 0.05 g (0.49 m/s²); the autopilot may raise it to ≈ 0.1 g (0.98 m/s²) to avoid an
  overshoot; ≥ 0.15 g only in special laws (TCAP).
- Two law families: constant-acceleration (parabola / circle): start when Δh = ḣ²/(2a); or exponential: ḣ_cmd = Δh/τ,
  start when Δh = τ·ḣ, with τ = ḣ₀/a so that the initial pull equals the limit (US 4,609,988). Example: ḣ₀ = 7.62 m/s
  (1500 ft/min), a = 0.49 m/s² → parabola starts at 59 m (194 ft) and lasts 15.5 s; exponential τ = 15.5 s, starts
  at 118 m. The Boeing patent's final gain 0.14 s⁻¹ (τ ≈ 7 s) is the altitude-hold tracking gain.
