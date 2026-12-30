# traffic_windows — the traffic windows every method flies

One layer below every method (architecture plan step 4, the user 2026-11-13: "数据/窗口 以及相关构建代码只有一份"): which
flights may be commanded, who joins and who is taken over, the window kinds, the scene with each flight's runway in force
R and go-around flag G, the window rules 1–7, and the record a window is kept as. The two-tier model
(`learning/ts_transformer`) and the optimizer (`optimization/traffic/layer_window.py`) read the same windows; each
method computes its own start state from the window's rows. No module here imports a method (through the labeller,
`flight_series.channels` loads: the data lane's own package since architecture review 2.3). Design and status:
`docs/architecture_lanes_plan.md`, step 4 (the full text of each rule is in the module docstrings named below).

- `commandable.py` — rule 1, decided first from the data alone: a flight may not be commanded when the labeller refused
  its track, its track has an impossible step, or its airframe cannot be flown (no type, no flight model:
  `flight_scenarios.scenario.airframe_refusal`, also the published observed baseline's rule, EV25); it stays
  traffic. A method that cannot fly a commandable flight counts it as its own failure.
- `recorded.py` — a flight on its 2 s rows (`Recorded`); its R at a row is `Recorded.runway_in_force`, the ONE rule
  (`at_step` and the optimizer's recorded traffic read it); G comes from the artefact, never detected here.
- `scene.py`, `multi.py` — the scene of an airport and split, the windows of several commanded aircraft (rules 2–7).
  A held scene (`Held`, `held_for`; the case export, 2026-11-27) holds one window's flights near its time and refuses a
  question outside its span; no compressed window and no window A draw on it.
- `traffic_levels.py` — the setting `recorded_traffic` (user 2026-11-20): `arrivals` (default, the old scenes) <
  `departures` < `all` add the recorded-traffic artefact's kinds (C41) to the scenes (`recorded.traffic_track`: R none, G
  false, no landing, never over the threshold; under a contract with a holding time, `ifr-departures-v3`, a departure's
  rows from 10 min before its roll start are constructed at read time, `recorded.ground_rows`, design S12); never commanded, never the anchor, never drawn by A or D; a compressed
  window does not move them (placeholder, `CompressedScene`). Campaign settings and set headers hold it; the optimizer
  reads every level (S7: a non-arrival is traffic, no landing slot), the evaluation's methods refuse a level above
  arrivals. Design `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`.
- `kinds.py`, `kind_names.py` — the augmented kinds A, D, B, compressed (`kind_names` is a leaf: a reader of records
  needs no scene).
- `motion.py` — the 2 s motion and window B's move (`moved_positions`, the one form of a moved position).
- `judge.py`, `established.py`, `runways.py` — the separation judge's inputs on the instruction language.
- `answering.py` — who answers for a loss in a window (`classify`, `Answering`, the pairs): every method's judge reads it
  (moved from `ts_transformer/multi/separation.py`, architecture review 2.6, 2026-11-20); `multi.span_key` names a span
  in the records.
- Not here: the judge of one flown track (`data_pipe/track_judge.py`, above this layer: it reads the executor's
  states and `landing_judge`; architecture review 2.6, 2026-11-20).
- `record.py` — `WindowRecord`, the one format every method reads a window from; `traffic-fixed-windows-v1` (the set of
  2026-11-09, `ts-fixed-windows-v1`, is refused by name).
- `fixed_sets.py` — the fixed sets (D295): `split_windows` opens a split, `real_list` / `augmented_list` draw,
  `rebuilt` rebuilds a record strictly, `rebuilt_as_drawn` a stage D round's record (the commanded aircraft it kept).
  A set is built by `learning/run_ts.py fixed_windows` (R91) from a clean tree, on the val days by default, on the test
  days only with `--test`; a window is kept only when both methods can fly every commanded aircraft. Every reader opens
  a list through `record.checked_list`: a list of the test days only with `--test` (C32; the user, 2026-11-16).
- The test days are read once for each model and reader: the ledger is `data_pipe/labeller/test_reads.py`.
