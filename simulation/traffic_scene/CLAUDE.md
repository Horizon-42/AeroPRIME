# traffic_scene — the shared multi-aircraft scene

The data-flow pieces that BOTH the two-tier model (`learning/ts_transformer`) and the optimizer
(`optimization/traffic`) read: one definition each, no torch, no casadi. Moved here from `ts_transformer`
on 2026-11-02 (the user: "既然是公用的 而且是数据流的部分 … 提出来作为公共库", like `evaluation`).

- `separation.py` — the ONE loss-of-separation judge (JO 7110.65BB IFR as written; ts contract C36); `step_losses` = the
  losses at one instant + the wake behind each aircraft over its threshold (both sides call it); `step_judged` = the same
  with every judged pair and its margin (stage D's margin shortfall, D301).
- `final.py` — an aircraft against a runway (`relative_to_threshold`: before, right, track − course) and ESTABLISHED on
  its final (D92 as geometry: `0 ≤ before ≤ FAF`, inside the LPV cone of the runway's length, track ≤ 20°; D279: or on the
  course beyond the FAF to 10 NM within half the cone's half-width, `on_course_outside`). The optimizer's
  judge calls it; the two-tier scene reads its angle limit and `relative_to_threshold` and computes the region in C++
  (`Final.inside`), held equal to `inside_final` by `test_prior_speaker`'s region test (2026-11-04); go-around, a known track and the runway in force stay with
  the caller. `Separation.approach_clock_m` / `threshold_clock_m` (in `runway_schedule.py`) are the one approach clock.
- `runway_schedule.py` — FAA/CWT minima (`Separation`, `faa_separation`), wake categories, the earliest feasible landing
  time on the approach clock (`earliest_time`, first come first served: the optimizer's traffic block places its stream
  by it) (ts T3); owns the CWT table paths. The runway-intent scheduler (`schedule`, `sample_schedules`) was deleted
  2026-11-15 with no live caller.
- `grid.py` — the row grid and its clock: `parse_utc`, `OBSERVATION_S`, `interval_rows`, `first_interval_row` (the instruction artefact's rows),
  `row0_utc_s`, `first_step_utc_s` (a window's t0).
- Moved to `data_pipe/scenes/` (architecture step 2, 2026-11-11; they deal and cut the data): the day split, the
  held-out deals and the window records — `data_pipe/scenes/CLAUDE.md`.

Rules: nothing here imports `ts_transformer` or `optimization`; tests in `simulation/traffic_scene/tests` (in `run_all_tests.sh`
MODELING_SUITES).
