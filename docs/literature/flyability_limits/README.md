# Flyability limits — primary-source check

Retrieved 2026-11-18. Files downloaded into `/tmp/limit_sources_Bw3lIn/` (PDFs read with `pdftotext`, nothing executed).
Summary: items 1, 2, 5 confirmed (item 5 sits in a different sub-paragraph than written); item 3 confirmed with
a caveat on departures and circling; **item 4 differs: AC 120-71B no longer contains the stabilized-approach criteria.**

## 1. 14 CFR 91.117(a) — CONFIRMED (250 kt IAS below 10,000 ft MSL)

> "(a) Unless otherwise authorized by the Administrator, no person may operate an aircraft below 10,000 feet MSL at an indicated airspeed of more than 250 knots (288 m.p.h.)."

- Document: 14 CFR § 91.117 Aircraft speed, eCFR text current as of 2026-11-16 (eCFR "up_to_date_as_of").
- URL: https://www.ecfr.gov/api/versioner/v1/full/2026-11-16/title-14.xml?part=91&section=91.117 (send `Accept-Encoding`; curl `--compressed`)
- SHA-256 of the downloaded XML: `10cd7f7cb504ca81253bbe6990c13dc7e0f4dcec679e4df39aad262fcd3dff01`
- Note: (b) separately limits to 200 kt IAS at or below 2,500 ft AGL within 4 NM of a Class C/D primary airport.

## 2. 14 CFR 25.337(b), (c) — CONFIRMED (2.1 + 24,000/(W + 10,000), floor 2.5, cap 3.8; negative −1.0 up to V_C)

> "(b) The positive limit maneuvering load factor n for any speed up to Vn may not be less than 2.1 + 24,000/ (W + 10,000) except that n may not be less than 2.5 and need not be greater than 3.8—where W is the design maximum takeoff weight."
>
> "(c) The negative limit maneuvering load factor— (1) May not be less than −1.0 at speeds up to VC; and (2) Must vary linearly with speed from the value at VC to zero at VD."

- Document: 14 CFR § 25.337 Limit maneuvering load factors, eCFR as of 2026-11-16; source note: Amdt. 25-23, 35 FR 5672, Apr. 8, 1970.
- Notes: the eCFR prints "Vn" in (b) verbatim (probably a typesetting slip for V_D; the speed limit is not what the thesis uses). W is the *design maximum takeoff weight* (lb), not the current weight. (c)(2): linear to zero at V_D.
- URL: https://www.ecfr.gov/api/versioner/v1/full/2026-11-16/title-14.xml?part=25&section=25.337
- SHA-256: `86a7235b6063c228fd7524f342bbb71adea462cf9bea52e508c0f9be2c51e162`

## 3. ICAO Doc 8168 (PANS-OPS) Vol. II — CONFIRMED for approach; departure = 15°, circling = 20°

Edition read: Doc 8168 OPS/611, Volume II, **Fifth edition – 2006** (all amendments approved before 3 Oct 2006, with
Amendment No. 1 of 15/3/07 marked in the text). This is a third-party copy of the ICAO text, NOT an ICAO-hosted file
(ICAO sells the Doc; the current 7th edition was not obtained). **Check the value against the current edition before
quoting it as current.** The pdf page numbers are of the file; printed page labels in brackets.

Approach (25° or the bank for 3°/s, whichever is less):
- Part I, Sec. 4, Ch. 3 (racetrack and reversal procedure areas), 3.6.2 "Area parameters" f) [I-4-3-7/8, pdf p. 149]:
  > "f) average achieved bank angle: 25° or the bank angle giving a turn rate of 3° per second, whichever is the lesser;
  > Note.— If the TAS is greater than 315 km/h (170 kt), the bank angle will always be 25°."
- Part I, Sec. 4, Ch. 3, Appendix A, 2.3 "Flight technical tolerances" [I-4-3-App A-3, pdf p. 159]:
  > "a) Bank angle. 25° or the angle corresponding to a rate of turn of 3° per second, whichever is the lesser."
- Part I, Sec. 2, Ch. 3, Table I-2-3-1 "Turn construction parameters" [pdf p. 74; rows around I-2-3-5]: IAF/IF/FAF 25°, initial approach (reversal/racetrack, DR) 25°; General note 2:
  > "The rate of turn associated with the stated bank angle values in this table shall not be greater than 3º/s, except for visual manoeuvring using prescribed track."
- Part III, Sec. 2, Ch. 1, 1.2.4.1 [III-2-1-3, pdf p. 560]:
  > "For approach phases, the bank angle is 25°/(or 3°/s), except in the missed approach phase where a 15° bank angle is assumed."
- Part I, Sec. 4, Ch. 3, App. B, 2 [pdf p. 174]: "... based on a bank angle of 25° (or on that angle giving a turn rate of 3°/s, whichever is the lesser) ..."

Other phases (differ from a flat 25°):
- Missed approach, Part I, Sec. 4, Ch. 6, 6.4.3 f) [I-4-6-7/8, pdf p. 271]: "f) Average achieved bank angle: 15°." (Table I-2-3-1 also 15°.)
- Departure, Part I, Sec. 3, Ch. 3, 3.3.4 f) [I-3-3-5, pdf p. 99]: "f) bank angle: 15° average achieved;" — Table I-2-3-1 departure row: 15° for turn-area calculation; for the average flight path 15° until 305 m (1 000 ft), 20° between 305 m and 915 m (3 000 ft), 25° above 915 m (also Part I, Sec. 3, Ch. 3 Appendix 4.2.2.3, line 6185–6190 of the text).
- Circling, Part I, Sec. 4, Ch. 7, 7.2.2 c) [I-4-7-2, pdf p. 300]: "c) bank: 20° average achieved or the bank angle producing a turn rate of 3° per second, whichever is the lesser bank."
- Rate-of-turn formula, Part I App./formula table (3.23): "R = 943.27 ÷ V, or 3°/s, whichever is less" (V in km/h TAS).

So the "25° approach / 15° departure" guess is right only in part: 15° applies at departure turns up to 305 m (rising to 20°/25° with height) and in the missed approach; circling is 20°.
- URL read: https://peter2000.co.uk/aviation/icao-documents/8168-Volume-2-Construction-of-Visual-and-Instrument-Flight-Procedures.pdf
- SHA-256: `49d72685593c386401cd8caaad22b20c0dff2f7aaee898ae9e68f6c729b705f7`
- Volume I (Flight Procedures) was not read.

## 4. FAA AC 120-71B stabilized approach — DIFFERS: criteria are NOT in 120-71B

AC 120-71B (1/10/17) removed them and points elsewhere. Chapter 1, 1.3 "Summary of Changes", page 1-2:
> "The stabilized approach criteria has been removed from this AC and can be found in AC 91-79A, Mitigating the Risks of a Runway Overrun Upon Landing (include Chg 1)."
- URL: https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_120-71B.pdf — SHA-256 `5cec8425626e7f5bed41eb1e9ff24e8119585469a9b76d2361e6536be2264855`
- Searching the whole text for "1,000", "500", "sink", "fpm" finds no criteria.

Where the numbers actually are:

(a) AC 120-71A (2/27/03, cancelled by 120-71B, 1.2), Appendix 2 "Stabilized Approach: Concepts and Terms", p. 1 (pdf p. 14) — both values, in feet **height above touchdown (HAT)**, not airport elevation:
> "Flight should be stabilized by 1000' HAT in IMC, and by 500' HAT in VMC."
> "An approach is stabilized when all of the following criteria are maintained from 1000 HAT (or 500 HAT in VMC) to landing in the touchdown zone: ..."
> "The rate of descent is no greater than 1000 feet per minute (fpm). • If an expected rate of descent greater than 1000 fpm is planned, a special approach briefing should be performed. • If an unexpected, sustained rate of descent greater than 1000 fpm is encountered during the approach, a missed approach should be performed."
- URL: https://www.faa.gov/documentlibrary/media/advisory_circular/ac120-71a.pdf — SHA-256 `42b99d94740a3f9e9c799f94d694d38c44b6097e970be3ee2f7e0399bfc01385`
- Status: SUPERSEDED (cancelled by 120-71B). Cite as historical.

(b) AC 91-79A Chg 1 (4/28/16), Appendix 1 para 3.e, p. 5 — heights only, **no sink-rate number**:
> "The stabilized approach parameters should be confirmed at 500 ft (VMC) or 1,000 ft instrument meteorological conditions (IMC) above airport TDZE. ... If the approach is not stabilized at that altitude, a go-around/balked landing should be executed."
Para 3.b (p. 4): "The airplane should be stabilized on profile before descending through the 1,000-ft window or through the 500 ft above TDZ elevation (TDZE) window in visual meteorological conditions (VMC)." Para 3.c gives only "Multiplying the ground speed in knots (kts) by 5 provides a usable target 3 degree descent rate in ft per minute"; no 1,000 fpm limit appears in this AC (searched "1,000 f", "fpm", "sink").
- URL: https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_91-79A_Chg_1.pdf — SHA-256 `2f117cbe1f12ca4df76eef31fc12323e8976dab281b18e6273e987b78cfe2ace`

(c) AC 120-108 (1/20/11, CDFA), page 2, para 4.a — the only FAA AC still in force that reads 1,000 fpm that I found; it refers to AC 120-71:
> "... before descending below the minimum stabilized approach height; e.g., 1,000 feet above the airport elevation and at a rate of descent no greater than 1,000 feet per minute (fpm), unless specifically briefed. (Refer to AC 120-71.)"
- URL: https://www.faa.gov/documentLibrary/media/Advisory_Circular/AC_120-108.pdf — SHA-256 `cffacb23c8ed1fcb010d93ad6c7d6e984f1104d5ab6df4bfcb1cbc64616318dc` (I did not check whether 120-108 has since been cancelled or revised.)

Net: "sink rate ≤ 1,000 fpm" and "1,000 ft IMC / 500 ft VMC" are in AC 120-71A (superseded); 120-71B has neither; AC 91-79A Chg 1 has the heights (above TDZE) but no fpm limit. A thesis citing the 1,000 fpm limit should cite 120-71A (historical) and/or 120-108 4.a, and say so.

## 5. 14 CFR 25.125(b)(2) — CONFIRMED value, but the citation is (b)(2)(i)(A), not (b)(2)(ii)

> "(b) In determining the distance in paragraph (a) of this section: ... (2) A stabilized approach, with a calibrated airspeed of not less than VREF, must be maintained down to the 50-foot height. (i) In non-icing conditions, VREF may not be less than: (A) 1.23 VSR0; (B) VMCL established under § 25.149(f); and (C) A speed that provides the maneuvering capability specified in § 25.143(h)."

(b)(2)(ii) is the icing case: "(ii) In icing conditions, VREF may not be less than: (A) The speed determined in paragraph (b)(2)(i) of this section; (B) 1.23 VSR0 with the most critical of the landing ice accretion(s) ... if that speed exceeds VREF selected for non-icing conditions by more than 5 knots CAS; and (C) ..."
- Document: 14 CFR § 25.125 Landing, eCFR as of 2026-11-16; source note Amdt. 25-121 (72 FR 44666, Aug. 8, 2007), Amdt. 25-140 (79 FR 65525, Nov. 4, 2014).
- URL: https://www.ecfr.gov/api/versioner/v1/full/2026-11-16/title-14.xml?part=25&section=25.125
- SHA-256: `9e23e2742722c92372cb7ad7287fe4f35052b44c451d2eb80c05e56d8b5c5706`
