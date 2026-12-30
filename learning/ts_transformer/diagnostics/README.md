# diagnostics

One-off measurements that decide whether a planned mask is worth building. Each names the plan it serves and the
section its result is written in; a result is quoted from that plan, never from here.

| File | What it measures | Plan |
|---|---|---|
| `fetch_terrain_floor.sh` | downloads the terrain data: USGS 1 arc-second DEM and FAA DOF obstacles, 35 km around each airport, into `data/airports/<ICAO>/terrain-floor/` (ran 2026-11-21) | `notes/flow_and_terrain_mask.zh.md` §2.2 |
| `terrain_clearance_recorded.py` | T0, recorded part: the recorded arrivals' clearance over the terrain and the obstacles, train days | same plan §2.6 |
| `flow_terrain_select.py` | F0 (was the aircraft that lost separation already too early in the arrival sequence; would the weak rule refuse the recorded motion) and T0's model part (the clearance of the tracks a model flies), a stage D model on the select windows | same plan §1.6, §2.6 |
| `separation_mask_profile.py` | where a stage D window loop's time goes, and the separation mask's share of it (the user, 2026-11-21) | answered in the conversation; no plan |

Run a module from the repository root, the thesis env active: `./py -m ts_transformer.diagnostics.<name> --out <new dir>`.
A diagnostic that is read more than once becomes a runner under `experiments/`.
