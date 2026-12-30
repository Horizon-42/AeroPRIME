"""The data's scenes: the operating-day split of the two-tier line (`day_split`, the committed deal
`day_split_20260924.json`) and the held-out airports' deals (`held_out_split`). The windows of traffic cut from a day
are the traffic windows' (`traffic_windows`).

Moved from `simulation/traffic_scene/` (architecture step 2, 2026-11-11): they deal and cut the data, so they are the
data lane's. The scene's row grid (`traffic_scene.grid`, with the UTC clock `parse_utc`), its separation judge and its
geometry stay in `simulation/traffic_scene/`.
"""
