# scenes — the data's day split and held-out deals

Moved from `simulation/traffic_scene/` (architecture step 2, 2026-11-11). They read the scene's clock
(`traffic_scene.grid`, `parse_utc`); nothing here imports `ts_transformer`. Tests in `data_pipe/scenes/tests`
(in `run_all_tests.sh` MODELING_SUITES).

- `day_split.py` + `day_split_20260924.json` — the pinned operating-day deal (09Z cut; ts T4). Test days are sealed.
- `held_out_split.py` + `held_out_split_kaus_20261003.json` — a held-out airport's operating days dealt into three
  parts (KAUS: 33/32/32, seed 1337, by half year; outline D158); a held-out test artefact records the deal.
- The window record (`WindowRecord`) was `windows.py` here until architecture step 4.4; it is
  `data_pipe/traffic_windows/record.py` now, beside the rules that build the windows.
