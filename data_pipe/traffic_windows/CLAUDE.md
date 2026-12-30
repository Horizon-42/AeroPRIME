# traffic_windows — the traffic windows every method flies

One layer below every method (architecture plan step 4, the user 2026-11-13: "数据/窗口 以及相关构建代码只有一份"): which
flights may be commanded, who joins and who is taken over, the window kinds, the scene with each flight's runway in force
R and go-around flag G, the window rules 1–7, and the record a window is kept as. The two-tier model
(`learning/ts_transformer`) and the optimizer (`optimization/traffic/layer_window.py`) read the same windows; each
method computes its own start state from the window's rows. No module here imports a method (through the labeller,
`ts_transformer.data.channels` still loads: a lane exception of `tests/test_lanes.py`). Design and status:
`docs/architecture_lanes_plan.md`, step 4 (the full text of each rule is in the module docstrings named below).

- `commandable.py` — rule 1, decided first from the data alone: a flight may not be commanded when the labeller refused
  its track, its track has an impossible step, or its airframe cannot be flown (no type, no flight model:
  `flight_scenarios.scenario.airframe_refusal`, also the published observed baseline's rule, EV25); it stays
  traffic. A method that cannot fly a commandable flight counts it as its own failure.
- `recorded.py` — a flight on its 2 s rows (`Recorded`); its R at a row is `Recorded.runway_in_force`, the ONE rule
  (`at_step` and the optimizer's recorded traffic read it); G comes from the artefact, never detected here.
- `scene.py`, `multi.py` — the scene of an airport and split, the windows of several commanded aircraft (rules 2–7).
- `kinds.py`, `kind_names.py` — the augmented kinds A, D, B, compressed (`kind_names` is a leaf: a reader of records
  needs no scene).
- `motion.py` — the 2 s motion and window B's move (`moved_positions`, the one form of a moved position).
- `judge.py`, `established.py`, `runways.py` — the separation judge's inputs on the instruction language.
- `record.py` — `WindowRecord`, the one format every method reads a window from; `traffic-fixed-windows-v1` (the set of
  2026-11-09, `ts-fixed-windows-v1`, is refused by name).
- `fixed_sets.py` — the fixed sets (D295): `split_windows` opens a split, `real_list` / `augmented_list` draw,
  `rebuilt` rebuilds a record strictly, `rebuilt_as_drawn` a stage D round's record (the commanded aircraft it kept).
  A set is built by `learning/run_ts.py fixed_windows` (R91) from a clean tree, on the val days by default, on the test
  days only with `--test`; a window is kept only when both methods can fly every commanded aircraft. Every reader opens
  a list through `record.checked_list`: a list of the test days only with `--test` (C32; the user, 2026-11-16).
- The test days are read once for each model and reader: the ledger is `data_pipe/labeller/test_reads.py`.
