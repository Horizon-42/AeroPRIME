# FAA Order 8260.58D — the LPV final segment's W OCS (primary text)

Source: FAA Order 8260.58D, *United States Standard for Performance Based Navigation (PBN) Instrument Procedure Design*,
01/15/2025, chapter 3 section 4 (LPV and GLS final approach), pages 3-25 to 3-27; para. 1-2-2. The PDF:
`docs/literature/roll_rate_and_turn_response/papers/FAA_Order_8260.58D.pdf` (main checkout). Read for the procedure
masks' floor (the user, 2026-11-14: "只改 mask 下限，换成 OCS"); the code: `simulation/vocabulary/procedure.py`
(`Final.ocs_m`, `OCS_*` constants), C++ `floor_m`.

## Quoted text

**1-2-2. Formulas/Calculations.** "Formulas in this directive use degree calculations. The examples provided use only
two decimal places; therefore, the answers are approximate values. […] For the purposes of this order, the term “r”
represents the mean radius of the earth used in spherical calculations and is equal to 20890537 feet."

**3-4-4 b. OCS origin.** "All OCS surfaces begin at LTP elevation at a point 200 feet from LTP (see figure 3-4-4)
measured along course centerline and extends toward the PFAF. The longitudinal (along-track) rising W surface slope
begins at a calculated distance from the LTP (see formula 3-4-2)."

Formula 3-4-2 (OCS origin): d_origin = greater of 200 or 1154 − TCH / tan(θ).
Example: 1154 − 55 / tan(3.1) ≈ 138.45 feet, so d_origin = 200 feet.

**3-4-4 d (1) Width.** "The perpendicular distance from course centerline to the boundary is 400 feet at the origin,
and expands uniformly to 2200 feet at a point 50200 feet from LTP/FTP." Formula 3-4-4: W_boundary = 0.036 × d_LTP +
392.8 (200 feet ≤ d_LTP ≤ 50200 feet).

**3-4-4 d (2) OCS elevation.** "The LPV/GLS glidepath is considered to be a straight line in space extending from TCH.
To protect the straight-line glidepath, the OCS is a flat plane (does not follow earth curvature). The elevation of the W
OCS at any point is the elevation of the OCS at the course centerline abeam it. Calculate the W OCS angle using formula
3-4-5 and elevation at any distance beyond the OCS origin using formula 3-4-6."

Formula 3-4-5 (OCS angle): OCS_angle = atan(θ / 102). Example: atan(3.1 / 102) ≈ 1.74°.

Formula 3-4-6 (W OCS elevation):
OCS_elev = (r + LTP_elev) × cos(OCS_angle) / cos[(d_LTP − d_origin) × 180 / (r × π) + OCS_angle] − r,
d_LTP the along-track distance (feet) from the LTP, d_origin the distance from the LTP to the OCS origin.
Example: (r + 1125.4) × cos(1.74) / cos[(5280 − 200) × 180 / (r × π) + 1.74] − r ≈ 1280.35 feet.

## How the code reads it

- θ is the published glidepath angle of the candidate's CIFP procedure, TCH its threshold crossing height, LTP_elev
  the threshold's elevation; the floor is MSL, and above E in the masks.
- Between the LTP and d_origin the floor is LTP_elev ("all OCS surfaces begin at LTP elevation").
- The masks' region stays the LPV cone (`course_halfwidth_m`), not the W surface's half width; the X (4:1) and Y (7:1)
  surfaces beside W are not read. The DA (3-4-5 min HAT 200 ft) is mask 2's, unchanged.
- The test `test_the_ocs_floor_is_the_w_ocs_of_faa_order_8260_58d` checks the two worked examples above (the angle to
  the order's two decimals, the elevation within 0.1 ft).
