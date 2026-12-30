# trajectory_data_process — acquisition, harvest, datasets

`harvest/` is the download pipeline: fetch → reconstruct → assign (one runway per track) →
`tracks/` + `approach/`. CLI: `./py -m trajectory_data_process.harvest --airport KRDU`.
Geometry lives in `simulation/final_approach/` (see its `CLAUDE.md`); this tree is fetch, reconstruct,
store, roster.

**This file is an index**: each line ends in the ID of its full text in
`docs/data_pipe/trajectory_data_process/06-harvest-reference.md` (moved there verbatim 2026-09-16, with dated corrections). A new
fact gets a new ID there and one line here.

## Which rebuild — read before running anything

| need | flag | what it touches |
|---|---|---|
| an observed-record contract change (a new `source` field, a resolver fix, records without `crossing_span`) | `--observed-only` | `approach/` only (records, `summary.json`, report, publication); `arrivals/` and `lateral_pass_eligibility.json` untouched, no CZML (TD3) |
| an arrival-schema bump or evaluation-policy change | `--evaluate-only` | re-rosters `arrivals/` from stored `tracks/` and **DELETES `lateral_pass_eligibility.json`**, which nothing rebuilds for you — run `lateral_eligibility.ensure_lateral_pass_roster(<arrivals>/manifest.json)` right after (TD16, TD17) |
| a changed runway-data cycle or assignment method | `--reclassify-existing` | re-derives runway assignment — NOT the rebuild command (TD18) |
| a new download to add to the live root | `--merge-source <root> --jobs N [--no-czml --no-publish]` | reclassifies EVERY track, then deletes + rebuilds `arrivals/` and `approach/` in the same run; freeze the old root first if checkpoints must stay replayable (TD23, TD24) |

Never under a running ts campaign: a rebuilt roster changes every ts dataset split (2026-08-21: a
rebuild under a running campaign cost an arm). A harvest killed with SIGTERM can still
finish its write — confirm the process is gone (`kill -0`) before rebuilding downstream (TD19).

## Contracts

- **Harvest is manifest-only.** `tracks/manifest.json` rosters all four measured outcomes;
  `arrivals/manifest.json` rosters only assigned, CIFP-targeted, final-entry-cropped model
  inputs and records every exclusion. Scenario, optimizer-reference, and TS loaders follow that
  roster and never glob, so an orphan/rejected/stale JSON cannot enter a model split.
- The observed CZML's censored tail starts at the closest support sample and is timed by the
  record's trapezoid (finite-difference start speed); a start without a speed refuses the flight (TD26).
- The threshold event's `crossing_ground_speed_m_s` is GROUND speed (direct: interpolated at the
  bracket; censored: OLS over the same kept samples as the position fit), optional on read;
  evaluation judges the observed baseline on it as a STATED proxy (TD1).
- **The observed evaluation judges exactly the arrival roster's flights** (`arrivals/manifest.json`, the models'
  flights; each track checked against the roster's SHA-256); `summary.json` carries the roster's counts (TD30). One
  pass writes two reports: `evaluation_report.json` (every roster flight; the lateral-pass roster reads it) and
  `evaluation_report_flyable.json` (the flights a model can fly), and only the flyable one is published (TD30, EV25).
- Observed evaluation records carry a `crossing_span` and write `source.aircraft_type` whenever
  the identity resolves, dynamics or not (`source.mass_source` says where the mass came from);
  `final_time_s` stays on the last MEASURED row (TD2).
- `unassignable` (the receiver lost it) and `not_established` (not stabilised) must stay
  distinct outcomes — both counted, neither dropped (TD4).
- **Archived history rows are in FEET; `fetch_history_dataframe` output is in METRES** —
  `harvest.reconstruct_tracks` takes a REQUIRED `altitude_units`, no default, no sniffing (TD5).
- An arrival segment must not BEGIN on the ground: `arrival_segment` returns `"takeoff"`,
  rostered as `takeoff_in_segment` (75 flights, 64 at KSJC). The test is ALTITUDE ONLY and applies
  to the segment the ring cut produced, not the raw track (TD6).
- **The recorded kinds** (design `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`): `harvest.recorded_kinds`
  rosters `departures/` (a `not_landing` track assigned `departed`, from its lift-off ESTIMATED by `harvest.liftoff` →
  ring exit: the stored track starts at the ground flag's turn, mid-roll; S10) and `other/` (every other
  track off the arrival roster, each run inside the ring) under a root of the caller's, never the harvest root;
  manifest-only, SHA-256 per source (TD31).
- A landing ends at a sustained ON-GROUND run and a spatial crop keeps only the final contiguous
  run; `_complete()` requires BOTH dep and arr airports (TD7).

## Runway thresholds & TCH (static data feeding the harvest)

- **Every runway fact is the CIFP's** (threshold, elevation, course, TCH, width, length);
  `runway_thresholds.json` (`runway-thresholds-v4`) keeps only the airport reference point and
  elevation (OurAirports', kept by the user's decision 2026-11-04: they centre the 25 km slice and
  the two-tier frame), the runway roster and the plates' minima. No generator exists (TD8, TD29).
- **Per-runway TCH is published in the CIFP and is NOT 15 m** (15.27–18.11 m): LPV Path Point
  records, else the RNAV approach's runway leg where LNAV/VNAV minima are published (KRDU 32,
  KSMF 35R; `tch_source == "faa_cifp_approach_leg"`); only a runway with no RNAV procedure keeps
  `None` (KRDU 14). The PG runway record's TCH is the ILS/VGSI figure — not read (TD9).
- **The CIFP publishes NO minima — the decision altitude comes off the plates** in
  `data/RNAV_CHARTS/`, read once by `extract_approach_minima.py` into `published_minima` on every
  threshold (`runway-thresholds-v3`); 25 of 26 are vertically guided (KRDU 14 is not), and the
  plate's height is above TOUCHDOWN, so use `Runway.decision_height_above_threshold_m`. Nothing
  parses a PDF at harvest or training time (TD20).
- **Every threshold and course comes from the CIFP**: the Path Point LTP on an LPV runway, the
  Runway record's LTP otherwise (the OurAirports end was 39.4 m off at KSMF 35R — its whole
  runway read as lateral fails); the course is the centreline through both ends' Runway records
  (OurAirports' whole degrees were up to 0.45° off); a configured runway whose ends are not
  reciprocal raises (TD21, TD29).

## Altitude outlier repair

- **Repaired in the VIEW at read time, never in `tracks/`** — editing the store breaks the
  roster's per-record SHA-256, `--reclassify-existing` and `source_integrity.retained_rows` (TD10).
- Criterion: deviation from the ±2-sample median exceeding BOTH 100 m AND `25 m/s × min(adjacent
  gap)` — both halves are load-bearing (TD11); incidence ~0.0027 % of samples, only
  `samples[i][3]` changes, a row is never dropped (TD12).
- Audit/republish: `./py -m trajectory_data_process.altitude_outliers [--rerender-czml]`; stored
  `observed_threshold_event`s were fitted from raw samples — only `--reclassify-existing`
  re-derives those; `--rerender-czml` with a trial policy is refused (readers apply the default) (TD13).

## Constants

- Outlier filter (`harvest/altitude_filter.py`, single source; `AltitudePolicy`):
  `half_window = 2`, `min_deviation_m = 100.0`, `max_vertical_rate_m_s = 25.0` (TD14).
- Arrival truncation (`arrival_segment.py`): `ENTRY_RADIUS_KM = 25`, `ENTRY_HYSTERESIS_SAMPLES = 3`,
  `LOCAL_START_RADIUS_KM = 5`, `GROUND_START_AGL_M = 100` (empty band on v5; on v7 NOT —
  helicopters and light aircraft flying low straddle it, 93.1 m excluded vs 114.9 m kept);
  `field_elevation_m` is REQUIRED — the waypoints are HAE (TD15).
- Arrival manifest schema: `harvest-arrivals-v7-measured-crossing-in-slice` — a measured
  crossing is inside its slice (the slice ends on the bracket's post-crossing sample; the landing
  sample and `flight_key` do not move) and `entry_time_utc` is the first kept sample's own time
  (ms). The loader reads ONLY this version, or a frozen generation's bytes (TD16, TD22, TD23).

## Generations & merging

- **A checkpoint replays only against the bytes it trained on**: an old live root is MOVED aside
  and frozen (`harvest.generations freeze`, `FROZEN.json`, registered in `FROZEN_GENERATIONS`),
  and ts replays find a checkpoint's manifests by digest (`repo_layout.checkpoint_arrival_manifests`)
  (TD23).
- A merge keeps every source's exclusion audits, flattened, in `provenance.merge.sources`
  (`store.integrity_audits` reads them), and a plain download REFUSES a merged/rebuilt root (it
  used to clear `tracks/` in place) (TD24).
- A killed harvest's staging directories (`harvest/staging.py`) are listed at the end of every run and
  removed only by `--remove-staging-leftovers` (no lock: never swept automatically); a moved-aside
  `tracks/` is kept while `tracks/` is missing (TD25).
- **KAUS is the held-out TEST airport, in its own root `data/harvest-heldout/`** — never in (or merged into)
  the live `data/harvest/`, whose every `K*` airport `discover_k_airports()` trains on by default (TD27).
- A merge / reclassification needs the ADS-B sidecar only for a track WITHOUT source timing; with none on
  disk it records `absent` and the first lookup raises by name (`AbsentSidecar`) (TD28).
