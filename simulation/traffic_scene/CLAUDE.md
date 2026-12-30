# traffic_scene — the shared multi-aircraft scene

The data-flow pieces that BOTH the two-tier model (`learning/ts_transformer`) and the optimizer
(`optimization/traffic`) read: one definition each, no torch, no casadi. Moved here from `ts_transformer`
on 2026-11-02 (the user: "既然是公用的 而且是数据流的部分 … 提出来作为公共库", like `evaluation`).

- `judge_rules.py` — the rules of the ONE loss-of-separation judge (JO 7110.65BB IFR as written; ts contract C36), one
  function each (J1–J20), and the named judge contracts that compose them (`ifr-arrivals`, `ifr-departures-v1` = S10,
  `ifr-departures-v2` = S11 + the release read from the flown position at the roll start, `Traffic.before_at_roll_m`,
  `ifr-departures-v3` = v2 with each departure in the scene 10 min before its roll start, holding then rolling,
  `JudgeContract.departure_holding_s`; `ifr-departures-v4` = v3 with J21/J22 for J6/J7: on wide parallels 5-8-5 by the departure's first turn in its first 40 s after lift-off, `separation.departure_turn`, `Traffic.departure_turn_deg`, the user 2026-11-25; the mask and the optimizer refuse v3 and v4 until built for them).
  A contract never changes; a change of a rule is a new contract (design `docs/simulation/traffic_scene/judge_rules.md`).
  The mask asks the same functions: its pair table (`vocabulary.masks.separation.pair_case`) under `ifr-arrivals`
  (mask rule 102), and under the windows' contract with a departure's tables by time (mask rule 104, design §6).
- `separation.py` — what the rules read and return (`Traffic`, `Loss`, `Judged`, kinds, measures, runway lines) and the
  composition under a contract: `step_losses` = the losses at one instant + the contract's threshold rules on each
  aircraft over its threshold (both sides call it); `step_judged` = the same with every judged pair and its margin
  (stage D's margin shortfall, D301). A caller passes the contract: a window's `scene.judge` (from the setting
  `recorded_traffic.judge`). A `Loss` carries its measure and whether the heights count (the optimizer's row family,
  §7); `answers_over_threshold` is the one rule of who answers over the threshold (a landed aircraft: J14, J15 only,
  §5.1); `against_departure` the one scene of an aircraft against a departure at T instants (the mask's tables, the
  optimizer's landing-time rows).
- `final.py` — an aircraft against a runway (`relative_to_threshold`: before, right, track − course) and the geometry of
  ESTABLISHED (D92: `0 ≤ before ≤ FAF` inside the LPV cone of the runway's length, `inside_final`; D279: the course beyond
  the FAF to 10 NM within half the cone's half-width, `on_course_outside`; the angle limit). The one composition is
  `vocabulary.established.established_at` (the region in C++, `Final.inside`, held equal to `inside_final` by
  `test_prior_speaker`'s region test); every judge reads it through `traffic_windows.judge`, the optimizer's too
  (architecture review 1.1, 2026-11-20). `Separation.approach_clock_m` / `threshold_clock_m` (in `runway_schedule.py`)
  are the one approach clock.
- `runway_schedule.py` — FAA/CWT minima (`Separation`, `faa_separation`), wake categories, the earliest feasible landing
  time on the approach clock (`earliest_time`, first come first served: the optimizer's traffic block places its stream
  by it) (ts T3); owns the CWT table paths. The runway-intent scheduler (`schedule`, `sample_schedules`) was deleted
  2026-11-15 with no live caller.
- `grid.py` — the row grid and its clock: `parse_utc` (the ONE ISO-UTC reader, a text with no zone refused; the judge's wind
  readers use it too, architecture review 1.10), `OBSERVATION_S`, `interval_rows`, `first_interval_row` (the instruction artefact's rows),
  `row0_utc_s`, `first_step_utc_s` (a window's t0).
- Moved to `data_pipe/scenes/` (architecture step 2, 2026-11-11; they deal and cut the data): the day split, the
  held-out deals and the window records — `data_pipe/scenes/CLAUDE.md`.

Rules: nothing here imports `ts_transformer` or `optimization`; tests in `simulation/traffic_scene/tests` (in `run_all_tests.sh`
MODELING_SUITES).
