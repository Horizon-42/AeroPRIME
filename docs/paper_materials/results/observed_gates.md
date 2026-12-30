# The threshold gates on the observed arrivals (flyable baseline)

Table: `observed_gates.tex` (`tab:observed_gates`). Read 2026-11-14 from the rebuilt reports (two-tier2 c2262148):
`data/harvest/<A>/approach/evaluation_report_flyable.json` for KMSY, KRDU, KSJC, KSMF, KSTL and
`data/harvest-heldout/KAUS/approach/evaluation_report_flyable.json`. Counts are of the rows' `verdict`,
`lateral_result`, `vertical_result`, `speed_result`; fast/slow is the judged speed against `bounds.speed_upper_ms`;
high/low is the sign of `vertical_m`. Every cell was checked by hand against these files.

## Per airport

| Airport | Flights | Pass | Fail | Indeterminate | Pass (%) | Left out: no type / no flight model |
|---|---:|---:|---:|---:|---:|---|
| KMSY | 7,597 | 7,167 | 421 | 9 | 94.3 | 19 / 80 |
| KRDU | 19,898 | 19,041 | 856 | 1 | 95.7 | 464 / 3,840 |
| KSJC | 15,161 | 14,997 | 161 | 3 | 98.9 | 239 / 1,372 |
| KSMF | 8,836 | 8,662 | 165 | 9 | 98.0 | 48 / 340 |
| KSTL | 14,385 | 14,005 | 366 | 14 | 97.4 | 123 / 172 |
| KAUS (held out) | 26,287 | 24,672 | 1,589 | 26 | 93.9 | 586 / 2,006 |
| Five training airports | 65,877 | 63,872 | 1,969 | 36 | 97.0 | |
| All | 92,164 | 88,544 | 3,558 | 62 | 96.1 | 1,479 / 7,810 |

Fail causes per airport (a flight in each gate it fails; the table merges fast + slow into speed, high + low into vertical):

| Airport | fast | slow | high | low | lateral |
|---|---:|---:|---:|---:|---:|
| KMSY | 213 | 0 | 209 | 4 | 1 |
| KRDU | 717 | 13 | 37 | 77 | 31 |
| KSJC | 128 | 5 | 3 | 29 | 0 |
| KSMF | 155 | 1 | 8 | 3 | 1 |
| KSTL | 337 | 1 | 24 | 7 | 0 |
| KAUS | 1,567 | 3 | 18 | 3 | 3 |

Flights failing two gates: 38; three gates: 1 (40 extra counts, 3,598 in all).

## 正文要交代 (what the body text must state)

- **Population.** 101,453 arrivals of the arrival roster; 9,289 left out because no model can fly them: 1,479 have no
  identified aircraft type, 7,810 a type with no flight model. They stay in the training data; the baseline that the
  generated trajectories are compared with holds only the flyable flights (EV25).
- **The crossing.** The point where the track crosses the threshold plane; for an observed track it is placed by the
  short final line (robust line over the last 1,500 m) or the fitted tail (EV9, EV24).
- **The gates.** Lateral: half the published runway width (15.24–22.86 m). Vertical: ±22 m from the published glidepath
  (LTP + TCH; ICAO Doc 9613 Baro-VNAV); LPV, or LNAV/VNAV where published. Speed: the stabilized-approach window of FSF
  ALAR 7.1 — from V_REF (lower edge, scaled with √n for the load factor n) to V_REF + 20 kt (upper edge), anchored on
  the type's published approach speed (FAA Aircraft Characteristics Database).
- **The observed speed.** V_c is the fitted ground speed plus the METAR headwind at the crossing time; without a METAR,
  the ground speed is used (stated in the report).
- **The observed window.** The flight's mass is not measured, so V_min is taken at the type's minimum operating mass and
  V_max at its maximum landing mass (V ∝ √mass). A business jet or airliner whose minimum mass is not published takes its
  class's median ratio of minimum mass to maximum landing mass (business jets 0.655 over 24 types, airliners 0.642 over
  35; EV26); 6,267 flights are judged on such a derived window. A model's window uses its own mass at the crossing.
- **Reading the fails.** Almost all fails are too fast (3,117 of 3,558); the median excess over V_max is 1.24 m/s (upper quartile 2.41 m/s). Too high is
  concentrated at KMSY (209 of 299).
- **Indeterminate** (one row in the table). 43: the track has no straight final line before the threshold, so the height cannot be read;
  11: the type (C501, LJ55, ASTR) has no published approach speed; 8: the track does not stay before the threshold
  plane up to the crossing, so no gate can be read.
- **Not the training population.** This table covers all six airports and all 90 operating days. The training data
  (`dataset_table.tex`, `tab:dataset-split`) is narrower in three ways. (1) It holds five airports: KAUS is the held-out
  test airport, labelled only in its own test artefact (28,455 labelled). (2) It is split by operating day, and the
  split table counts only Train 44,303 and Val 6,827 (the project's select split); the 28 test days (the sealed val
  split 10,640 + test 9,709 labelled) carry no count there (D85). (3) It uses a different rule. Its roster asks only
  for the lateral gate (`lateral_pass_eligibility.json`, 72,247 flights at the five airports), so it also keeps flights
  with no identified type or no flight model; the labeller then refuses 702. Instruction artefact v24_20261101 (+ `_test`,
  `_kaus`), read 2026-11-14: 71,479 labelled + 702 refused = 72,181, 66 fewer than the roster (not yet traced).
  For a comparison with a model on the test days, read the gates on the same days and airports.
