# ts_transformer reference — experiment runners (anytime / calibrated ETA / latent lines)

Full text behind the index lines of `learning/ts_transformer/CLAUDE.md`, moved here
VERBATIM on 2026-09-16 when that file had grown to 118 KB (1,202 lines) and was loaded into
every ts session. Only the `### <ID>` headings are new (R1 and R5 also carry the one-line group headings that introduced them). Every heading has exactly one
index line in CLAUDE.md that ends in its ID; find one with `grep -n '^### C7 ·' docs/learning/ts_transformer/reference/*.md`.

**Maintenance: when a fact here changes, edit it HERE and keep its index line true; a new fact
gets a new ID here and ONE new line in the index.** Measurements and campaign evidence still
belong in the design documents.

**2026-09-18:** the main line's 2026-09-14…09-17 additions to that CLAUDE.md (the control
contracts, the two-tier axes and traps) were placed here the same way when this branch was
rebased — same rule, new IDs.

### R10 · the instruction labeller: `instruction_signals` → `instruction_spec` → `instruction_labels` → `instruction_conformance`; `instruction_figures`

2026-09-23; v4 since 2026-10-03 (`docs/learning/ts_transformer/two_tier/design/vocabulary.md` §4, §12.1 A1–A3, A8, A20; artefact contract C30).
`instruction_signals --out <new dir> [--airports …] [--workers N] [--limit N]` deals the eligible arrivals by the
committed day split (C32; refused when the harvest's days are not its days), reads the train, select and val flights
(process pool, 500 keys per chunk, spawn) — a test day's flight is only counted from the roster, with how many of
them the per-flight split also holds out — and writes the signals (with the day split) and `candidates.json`;
`--limit` is a SMOKE option recorded in `signals.json`: a random sample of N flights per airport and split, seed 1337 (`LIMIT_SEED`, since A17, design D55; before, the first N sorted keys — 94 % one callsign). Since 2026-10-02 the rows are on the UTC clock's even seconds
(`data.series.on_utc_steps`; multi-aircraft design §2.1). `instruction_spec --dir <new> --spec-from <artefact>`
measures nothing: that artefact's `spec.json` and `measurements.json` are copied byte for byte with a
`spec_from.json` (`artefact.keep_spec`). `instruction_spec --dir` measures on TRAIN only, and only on the flights and
rows the labeller admits (`read.admit`; the refusals are counted in `measurements.json` `not_admitted`), and writes
`spec.json` (`measure.SUGGESTED` + `MeasuredValues`, the git state) with `measurements.json`: each value it fits from
data beside its rounder candidates and the fit each leaves (design D15) — the spec takes the row the user chose,
`--candidate fitted|0.5|0.25|0.1` (required when measuring, refused with `--spec-from`; A18, D56: the formal artefact
uses 0.25), recorded as `chosen_candidate`; since A33 the climb nominal is the length-weighted median of the climb pieces
with G false (G's rows as the labeller reads them, `read.read_heights`, D19) and at most the climb class's 15° (`measure.climb_pieces`;
the others counted in `move_pieces.climb_pieces`) — the climb angles' distribution, and the altitude grid (A20, D58): fitted
on the level-offs above the airport elevation E (row 0 apart; at most three uniform segments from 0 to 5,400 m, break
points on a 15 m grid, steps of 15–600 m, 40 levels, the least sum of squared rounding errors by exact dynamic
programming, `measure.fit_altitude_grid`) beside the grid of D22, each with the rounding error of the level words
(`grid_candidates`); the spec takes the row the user chose, `--grid fitted|d22` (required when measuring, as
`--candidate`), recorded as `chosen_grid`. `instruction_labels --dir` reads
train, select and val with that spec and writes the sentences, `labels.json`, the readout (of val only the flights labelled and refused, since A37, D85; with, at each go-around row,
the words in force — vocabulary §9.4 — and whether its low pass lies past the threshold) and the labeller's reference
sample `conformance/` (C30), in the same run. `conformance --instructions` (until 2026-11-16 `instruction_conformance --dir`;
merged with R42's runner) reads that reference again with the code on
disk and prints the differences (information, exit 1 on any): since A29 (D73) every runner that uses the labeller on the
artefact (`instruction_figures`, `executor_spec`, `executor_replay`, `instruction_closed_loop`, the start, the backend)
runs the same check itself first; there is no passed record. `instruction_figures --dir [--count 24] [--seed 1337]` draws a seeded half
straight-in / half vectored sample of SELECT flights into `figures/` with an `index.csv` for a verdict column (never
val: the val days are read once, in the stage's validation readout, D85; A41). Every step
refuses to write over an existing file.

    python learning/run_ts.py instruction_signals --out <artefact> --limit 80     # a smoke build; no --limit for the formal one
    python learning/run_ts.py instruction_spec --dir <artefact> --candidate 0.25 --grid <the user's choice> \
        --closed-loop-final-lateral-m <Y_final> --closed-loop-final-vertical-m <H_final> --angle-lead-s <s> --speed-lead-s <s>
    python learning/run_ts.py instruction_labels --dir <artefact>
    python learning/run_ts.py conformance --instructions <artefact>

### R12 · the executor: `executor_spec` → `executor_replay`

2026-09-24; v4 since 2026-10-03 (`docs/learning/ts_transformer/two_tier/design/vocabulary.md` §5, §12.1 A4–A6, A9, A19; layout L31, contract C33).
`executor_spec --instructions <artefact> --dir <new dir> --start-rule <rule>` (`ts-executor-spec-v10`; since A19 no
`--word-clock`: a sentence is said on its own rows, D57; since A29 no digest of code, D73; since A32 the start rule, D77,
required: `displacement-2s`, `trailing-fit-8s` or `trailing-fit-15s` — the user's choice from A33, recorded under
`measurements.json` ``chosen``; the centred fit is refused)
refuses a dirty tree, an existing directory and a labeller that reads the artefact's reference otherwise (its check runs
first);
p = `ROLL_RATE_DEG_S` (5°/s, FAA Order 8260.3G App. E §4 ¶6.a, ICAO Doc 8168 Vol II); the executor makes no turn of its own,
so it has no time constant of one. Nothing is measured from data: the turn rates, the bank limit, the speed word's rate
(a_max, the speed envelope's largest acceleration: a speed word is a step of one grid value, D43), "unspecified"'s pace (a
speed step over the shortest speed hold, 0.25 m/s²) and the level bands are the vocabulary's, read at run time; each
candidate's published TCH, glidepath angle and DA are the artefact's (`candidates.json`, D61) and recorded in
`measurements.json`; the decision-altitude check takes no parameter (D38); the design's fixed choices (Δt, τ_γ, the γ̇
factor, the timeout factor) are module constants written into `measurements.json`. It writes the spec's reference tracks
with it, in the same run, and flies them again in every way before it ends (R42).
`executor_replay --instructions --executor --split {train,select} --out <new dir> [--per-airport 0 = every flight]
[--seed] [--chunk 500] [--row-interval-s 2|4|8] [--closed-loop]` is the readout: own-dynamics flights and a stand-in's
(the performance index's substitute) reported apart, a flight without aircraft dynamics counted (C31); each sentence put on
the row interval (design §4.8: the UTC multiples of Δ; a sentence the interval refuses is counted,
`drawn.refused_on_interval`); each airport flown in chunks, judged, written as control-path prediction records
(`records/<ICAO>/`) that `./py -m evaluation` grades; the drawn flights' observed records are linked read-only and graded
by the same evaluation code and paired by `flight_key`; `replay.json` (`ts-executor-replay-v7`; since A19 no count of heading words told with one a word clock skipped) holds every flight's row
and the table per group, airport, stratum and kind (with a go-around or not): the outcomes, the words inside their
envelopes per column with the envelopes' widths, the decision-altitude checks, the evaluation where the observed passes.
**No criterion is read** (design D7). With `--closed-loop` it flies the artefact's closed-loop sentences instead (C38,
R50): each from its first predicted step on the time clock, refused for another executor's parameters, each flight
required to fly its stored states again to its stored outcome (D74); each row adds the largest |e_y| and |e_h|, those on the rows without a correction
(D34) and the correction words per column, and each cell of the table the flights that left the observed path by more
than 300 m (`LEFT_THE_PATH_M`, the reading of vocabulary §9.7) and the correction words per sentence. Every replay's time
limit is the remaining observed time from the sentence's first row × 1.5 (`replay.time_limits_s`), not its rows. Select runs from a clean tree; **val is refused** (since A37, outline D85: the val days are read once, in the stage's validation readout). Every write refuses an existing directory. Tests: `tests/test_autopilot.py`, `tests/test_closed_loop.py` (every
write into `tmp_path`). `executor_sensitivity` is archived.

### R42 · `learning/run_ts.py conformance --executor` — the executor checked by what it flies: a spec's reference tracks flown again in every way, within the bounds (executor design §12.3)

**2026-11-16: `executor_conformance` and `instruction_conformance` are one runner, `conformance`** (the script audit):
`--instructions <artefact>` checks the labeller (R10), `--executor <spec>` then the spec, only after the labeller's check
passes (the executor's check reads the flights again). The text below names the old runner.

2026-10-01 (the user: the executor is checked by its tracks, not its source); **Since 2026-11-16 (the user: a check of the code runs where the code is checked, not in every run) these checks run only in the tests (`tests/test_formal_conformance.py`, on the formal artefacts), by `learning/run_ts.py conformance` and at a campaign's start (`campaign_train`; `prior_campaign`, `prior_holdout`, `prior_sizes` once a process); every other runner opens the spec with `replay.open_spec` / `closed_loop.open_closed_loop` and records no `checks`.** Before that, since A29 (D73, 2026-10-04) the check ran in
every process that opens a spec (`replay.open_executor` → `conformance.require_conforming_executor`) and this runner only
prints it. `executor_conformance --executor <spec dir> --instructions <artefact>`; the core is `autopilot/conformance.py`.
**The reference** (written only by `executor_spec`, with the spec, in the same run; `--write-reference` is gone): 50
labelled train flights an airport — the replay's draw (`replay.draw`, seed 1337, own dynamics; 250) — flown from row 0 on
their labelled words by the code that measured the spec: every cycle's states,
commands, wanted rates, sentence times, limits and modes, the done cycle, and each flight's verdict (`judge`) into
`<spec>/conformance/reference.{json,npz}`, with each flight's input digest (start state, airframe, frame, thrust, approach
speed, time limit, words, runway, the runways' geometry and vertical paths, the airport elevation E; reference
`ts-executor-conformance-reference-v4` since A29: no digest of code) and the bounds; written atomically, once. **The check**: the same flights rebuilt (inputs that moved
are refused by name — the data changed, not the executor) and flown in every way of `conformance.MODES` — `batch`
(`replay.fly_batch`), `staggered` (one executor, each flight from a seeded start in 0–30 steps, its words on its own rows),
`single` (`executor.single`, one flight at a time, driven as `fly` drives a batch) — each flight compared with its reference
up to its done cycle: states ≤ `STATE_BOUND_M` (1e-6 m) horizontally and vertically, every other float ≤ `ROUNDOFF` (1e-6;
ψ round the circle; NaN only against NaN), every limit, mode, done cycle, outcome, end row and word verdict equal; a way
that flies fewer flights fails; any difference refuses the opening by name (until A29 a passing check wrote a
`passed-<code>.json` named by a digest of the code, which the opening asked for instead). v11 (2026-10-01, 27 s): batch and
staggered 0 m apart, single 1.3e-8 m / 5.5e-10 m.

    python learning/run_ts.py conformance --executor outputs/learning/POOLED/executor/v11_20260927 \
        --instructions outputs/learning/POOLED/instruction_language/v5_20260926

### R50 · `learning/run_ts.py instruction_closed_loop` — the closed-loop reading: every labelled flight flown on its words with the corrections its flown path needs (design §4.9)

2026-10-04 (design §4.9, D32–D34, D42, D44–D46, §14.2 A9–A10, A12; contract C38; `learning/ts_transformer/autopilot/closed_loop.py`). `instruction_closed_loop
--instructions <artefact> --executor <spec dir> --row-interval-s 2 4 [8] [--chunk 256] [--device cpu]`, from a clean tree,
after `executor_spec`: refused unless the executor code passes the spec's reference and the labeller code the artefact's;
every Δ must divide the 16 s observation. Where `closed_loop/` exists, the Δ given are ADDED beside the stored ones (each one held refused by name; same schema and executor spec; the stored reference read as it was read first; the same flights drawn at each split; `summary.json`, the reference and `additions.json` gain them; not for a test artefact or with `--reuse`; `--reuse` reads the airframes changed since every commit that wrote a part of the reused reading; the user 2026-12-06). For each split (train, select, val) it draws every labelled flight
(`replay.draw_readings`, re-read and checked against the stored sentence; own dynamics and a stand-in's), puts each
sentence on each Δ and reads it in closed loop in chunks (`closed_loop.read_chunked`), writes
`<artefact>/closed_loop/<split>_<Δ>s.npz` and `summary.json` (the flights without a sentence by reason, the correction words
per column, the flights with a correction, the largest |e_y| / |e_h| and those on the rows without a correction (D34), the
last row's |e_y|, the flights done at their time limit, the rows past the end of the observed path, and the lateness of
the observed heading words said — the matched point's observed time at the row that says a word minus the word's 2 s time,
mean and percentiles, information), then the reference sample (train, 10 flights an
airport, every Δ written), read again before it ends. Written in a staging directory and renamed: an existing
`closed_loop/` refuses. `--workers N` (2026-10-04) reads the splits in up to N processes, each split drawn once (the
serial path's reading: the same files); `--parts P` (2026-10-05 for train as `--train-parts`; every split since 2026-12-07, when val and select read whole at 2 s ran past 26 GB) cuts each split into P consecutive blocks of its one
seeded permutation (`replay.part_of`), each drawn and read in its own process, and puts their sentences, their draw's
description and their numbers together in order (`join_parts`, `replay.merge_descriptions`, `merge_tallies`): the files and
the summary, its text included, are those of the split read whole. Measured 2026-10-05 on A25's artefact: a sixth of train
draws in 126 s and reads at Δ 2 s in 84 s with a 3.9 GB peak (train whole: 1,837 s, 14.4 GB); A30 ran `--workers 4
--train-parts 8`. `--check` runs the checks every reader runs (`require_conforming_closed_loop`:
the labeller's, the executor's, the closed loop's, D73) and writes nothing; there is no passed record. The observed words are said where the observed aircraft heard
them (D42, A10), at the nearest Δ row (D45, A12); a sentence has the flown rows.

    python learning/run_ts.py instruction_closed_loop --row-interval-s 2 4 8 \
        --instructions 4dTrajectory/outputs/POOLED/instruction_language/<artefact> \
        --executor 4dTrajectory/outputs/POOLED/executor/<name>
    python learning/run_ts.py executor_replay --closed-loop --split train --per-airport 30 --row-interval-s 2 \
        --instructions <artefact> --executor <spec> --out <new dir>

`--reuse <artefact>` (2026-11-01, the user: a change of some types' airframe flies only their flights): the sentences of
an earlier artefact's closed loop are copied, and only the flights whose identified or flown type has an entry that
differs in `simulation/aircraft/performance_index.json` or `simulation/aircraft/reference_speeds.json` between the reused closed loop's commit
and this one (`changed_types`), and the flights the reused reading refused, are flown again; first a seeded sample of
`--check-per` (100) copied flights of each split (each part of a split read in parts) and row interval is flown again and
must equal their reused sentences field by field (`same_sentence`), or nothing is copied. Refused unless the executor
parameters, the correction rule and the schema agree, the reused row intervals include this reading's, and the
observed flights, labelled sentences and candidate runways of the two artefacts are the same bytes (`SAME_FILES`). The summary's `reused` names the artefact and the changed types; each split and interval counts the
sentences copied, flown again and checked.

### R53 · `learning/run_ts.py closed_loop_start_check` — stored closed-loop sentences said through the start of a closed loop give back their states (vocabulary §12.1 A26, §12.2 item 7, D67)

2026-10-04 (`experiments/closed_loop_start_check.py`, `autopilot/start.py`). `closed_loop_start_check --instructions <artefact>
--executor <spec dir> --split train|select --row-interval-s 2 4 8 [--per-airport 50] [--seed 1337] [--chunk 2048] --out <new dir>`:
the labeller's, the executor's and the closed loop's checks run first in the process (`start.start` opens the spec,
D73; the run records their largest differences). For each Δ, the artefact's stored
closed-loop sentences of the split (`--per-airport` of each airport, seeded; 0 every one; an airport with fewer refused) are started `--chunk` at a time through
`start.start` — rebuilt from the harvest, their aircraft and approach speeds by the replay's rule, their time limits from
the sentence file — and said row by row (each its own rows, then "unchanged"). Each flight must give back its stored
states on every 2 s row while it flies (position and height within `STATE_BOUND_M`, the other columns — the track wrapped — within `ROUNDOFF`), be done at its
sentence's last row, time out as stored and be judged to its stored outcome (D74, since A31); `check.json`
(`ts-closed-loop-start-check-v3`) holds every flight; exit 1 when
any fails. The test of A26 on the artefact of A25 (§12.2 item 7).

    python learning/run_ts.py closed_loop_start_check --split train --row-interval-s 2 4 8 \
        --instructions <artefact> --executor <its executor spec> --out <new dir>

### R54 · `learning/run_ts.py training_export` — the Training sets of stage A: observed, open-loop and closed-loop sentences flown again (vocabulary §12.1 A23)

2026-10-04, two-tier v4 milestone A23 (outline §6). Per airport, `--per-stratum` (default 10) straight-in and as many
vectored flights of train and of select (`training_files.SPLITS`), a seeded (`--seed`, 1337) permutation per split and
stratum of the flights with a closed-loop sentence at every Δ (since A32, D86: no formal replay row is read; the stratum
the sentence file's, D70; `split_flights`, A36, takes any split — val for a readout a plan makes — and the Δ asked; stage
B's export calls it). Each flight: the observed track and its attitude; the open-loop sentence on the 2 s rows
with the labeller's envelopes; at Δ = 2, 4, 8 s the closed-loop sentence (each correction word marked; every word with
what it says, decoded by `Words`), its stored states, and its replay flown again here (`training_flights.closed_loop_batch`
+ `replay.fly_batch`, after the start's refusals, `start.require_startable`) — refused unless every 2 s row is within
`STATE_BOUND_M` of the stored states and the outcome is the stored one (D74, D86) — with the judge's crossing,
decision-altitude check and DA point, attitudes and envelopes on the flown track.

Writes `<root>/<airport>/training/<set-id>/sample.json` (`aeroviz-training-sample-v10` since A32: the same shape from
the closed-loop format v8; a v9 set is refused by the view) and its entry in
`<root>/<airport>/training/index_v4.json` (`aeroviz-training-index-v2`) — a NEW index beside the instruction-v3 view's
`training/index.json`, never read or written; a listed set is never overwritten; every airport is built before any is
written; from a clean tree. `--root` defaults to the frontend's public airports (the live data): a trial goes to a scratch
root. The live executor (`apps/aeroviz_backend/autopilot_segment/`) shares the flights' setup (`campaign/training_flights.py`,
a shared module, not a runner) and `./py -m aeroviz_backend.autopilot_segment.check_live --set-id <set> --out <dir>
[--flights-per-airport N --seed S]` flies every word of a published set against its sample, or of a seeded sample of
each airport's flights (the user, 2026-10-05: check on a sample; outline §6 item 6). The backend keeps a failed check for
its (artefact, executor spec) and refuses at once with its reason, and refuses a flight of a split its caller does not
give (A39, D109: the server and `check_live` give stage A's train and select; the frontend's reader likewise). The frontend's fixtures
(`apps/frontend/src/data/__tests__/fixtures/stage_a/`) are written by this code (`AEROVIZ_WRITE_FIXTURES=1`, tests
`test_training_export.py` and `apps/aeroviz_backend/tests/test_autopilot_segment.py`).

Measured on `v9_20261004` / `v14_20261004` into a scratch root (nothing published; the export waits for A25's artefact,
D66): 5 airports × 40 flights in ~2 min CPU, ~5 MB a sample; on KRDU's 4-flight trial 781 live segments 0 m from the
stored states, crossings equal to the export's.

### R56 · `learning/run_ts.py prior_train` — the prior of stage B: one run on every airport, or one fold (prior design §12 B3, B8; D39–D41, D75)

2026-10-04, two-tier v4 milestone B3 (the archived v3 runner of the same name is R15). One training run on the
artefact's train days, stopped on its select days (patience, `max_epochs`; the state of the best select epoch is kept),
under a selection rule (`--selection all|landed`, D75; `landed` also leaves out a flight stage A marks as faulty, D111).
`--held-out <airport>` makes a fold: it trains on the other airports alone and scores the held-out airport's select days
after training (`held_out.json`: the teacher-forced loss per step and the first-step runway, top-1). The shape and the
training values are flags (configuration A is the default; `prior_campaign` passes B, C, D). Before training, the
largest batches' memory is measured at the run's size and the run refuses to start if GPU or host would not hold it
(`memory.json`; `--memory-check-only` stops there). `--sample N` is a smoke (N sentences of each airport and split, a
fixed seed: no result). Writes a new `--out`: `config.json` (`ts-prior-checkpoint-v8`; its identity holds the data the
run read, each split's selection counts and signals sha256 — never shown for val, D120), `checkpoint.pt`, `history.json`,
`procedure_masks.json` (the masks' set and the procedure data's digests, §8 item 2). It prints the selection of train and
select only (D85). From a clean tree unless a smoke. Measured (B5, configuration C at Δ = 4 s on `v12_20261005`): 35 s an
epoch on all five airports, a fold 11–20 min, the base 17 min (25 epochs). `--schedule cosine` (D261; a cosine run
needs `--patience` ≥ `--max-epochs`); each epoch's row of `history.json` has its last learning rate and the mean and
largest gradient norm before the clip. `--lr-range-steps N` (`--lr-range-low`, `--lr-range-high`): the learning-rate
range test instead of training, `lr_range.json` beside `config.json` and `memory.json` (R82). Tests: `tests/test_prior_train.py`.

    python learning/run_ts.py prior_train --instructions <artefact> --executor <spec> --row-interval-s 4 --variant full \
        --selection landed [--held-out KSJC] --out <new dir>

### R57 · `learning/run_ts.py prior_free_generation` — the prior speaks, the executor flies (prior design §12 B4; D68–D72, D96, D106, D119, D128)

2026-10-04 (the archived v3 runner of the same name is R17). A prior run (`checkpoint.open_prior`) speaks to `--per-airport`
flights of each airport of a split, drawn with `--seed` (D55) from the flights INSIDE the prior's selection only
(`free_generation.draw_inside`, the user 2026-11-15: the 1000 test flights drawn from every flight held 986 inside; an
airport with fewer inside is refused — on val or test only after the read is claimed, since the count reads the split: such a claim stays unspent and blocks the model's read until it is moved aside by hand, with the user's word; the readout's outside sides stay, empty), `--samples` times each; each flight starts through the
start of a closed loop (`autopilot.start.start_moved`, `NO_MOVE`) and the shared step (`speaking_loop.SpeakingLoop`):
the speaker under the procedure masks and D68's bound, each flight's own random numbers (`flight_numbers`), the
executor flying each row (a row it refuses leaves the loop as it was), the judge's outcome. Writes a new `--out`:
`config.json`, `sentences.jsonl`, `sentences.npz` (`ts-prior-free-generation-v4`: words, states, the probability and
permission of "go-around", the rows on the final, the words the masks blocked), and `readout.json` LAST — by airport and
stratum, the flights the prior's selection keeps and those it leaves out for a faulty track or by their stored outcome
apart (D111). `--split val` is the base's one val readout (D85): the run takes the val read's lock (`lock_val_read`),
checks every option, then claims the read with its options (D128) before reading val, and marks the claim spent once
`readout.json` is written; a rerun goes only to the claimed output with the same options; a smoke never reads val.
`--chunk` flights fly in one loop (the campaign passes it). From a clean tree unless a smoke. Measured (B5): a fold's
400 sentences at one airport 3–5 min, the base's 2,000 on val 8.4 min (CPU loop, one thread). Tests:
`tests/test_prior_free_generation.py`.

`--campaign <stage D campaign> --round <r>` speaks with that round's model instead of `--prior` (2026-11-16, the user:
D309 r10 on the 1000 test flights the baselines read): a formal stage D campaign, the round done, the campaign's
instructions or a test artefact opened from them, its executor; flights drawn by its base's selection as before.
`--procedure-rules` other than the campaign's (its own is refused); reader `campaign_free_generation[_<rules>]`;
`--split val` refused; `config.json` records the campaign, the round and its checkpoint sha256.

    python learning/run_ts.py prior_free_generation --prior <prior_train run> --instructions <artefact> --executor <spec> \
        --split select --airports KSJC --out <new dir>

### R58 · `learning/run_ts.py prior_validation` — the base's one val readout without its free generation (prior design §12 B5; D85, D119, D128)

2026-10-05. On the base (not a fold, not a smoke prior): the teacher-forced loss per step of the val sentences under its
selection, pooled and by airport, and the share of the labelled words the procedure masks block, inside the selection and
outside it by reason. Claims the val read as `prior_free_generation` does (its own claim, `val_read_prior_validation.json`;
its options: the split and the device); `--split select --smoke` reads the select days instead (a smoke never reads
val). Writes a new `--out`: `config.json`, then `readout.json` (`ts-prior-validation-v3`). 161 s for the base of B5.
Tests: `tests/test_prior_validation.py`.

### R59 · `learning/run_ts.py prior_select` — the choice of the cross-validation (prior design §5; D39, D40)

2026-10-05; B15 2026-10-13. After steps 1 and 2: the score of an arm is the mean held-out loss of its five folds; the
seed scale the difference of configuration A's two seeds; among the configurations (A and C) within twice the seed
scale of the best, the fewest parameters. The variant is `full` (`prior_choice.VARIANT`, D39). A fold is read only
complete and of its arm (every shape and training value, the seed, the selection `landed`, one data identity) and with
a finite score. Writes `choice_configuration.json` once (`ts-prior-choice-v1`). The campaign runs it; its rule is part
of the behaviour check. B5 (2026-10-05, `ts-prior-campaign-v3`) also compared B and D and chose the variant
(`choice_variant.json`). Tests: `tests/test_prior_campaign.py`.

### R60 · `learning/run_ts.py prior_campaign` — the cross-validation and the base as one campaign: 15 fold runs, the choice, the base and its val readout (prior design §5, §12 B5, B15; D108)

2026-10-05; B15 2026-10-13. Steps, one at a time on the GPU, each a runner in its own process with its log:
configurations C and E (`prior_choice.CHOICE`; variant `full`, seed 1337) and C again (seed 2024) on the five folds, each fold's free
generation at its held-out airport (select, 200 flights × 2); `prior_select`; the base on every airport,
`prior_validation` and `prior_free_generation --split val`. Every training run reads `landed`. **Since 2026-11-16 (the user) the behaviour check and the conformance checks run once a process, at the start or a resume (`open_campaign`), and the steps run none; before each step only the clean tree is checked.** Until then, before each step: a
clean tree (unless a smoke) and the behaviour check (`prior_behaviour`, R61) giving the start's answer bit for bit — its
settings (seeds, selection, variant, configurations, free generation, temperature, D68's bound) are the code on the
disk's; a difference stops the campaign by name; each step's
commit is recorded as information only. Resumable: a step is done when its last file exists; a step a kill left is moved
aside as `<dir>.aborted-<UTC>` and run again; a done val step's claim is marked spent if a kill left it unmarked. `--smoke
N` runs every step small. Writes `campaign.json` (`ts-prior-campaign-v5`: v4's records with the letters by width, then
depth, 2026-10-25), the steps' directories, `logs/`. B5 (`prior_base_20261006`, B5's letters, v3 with B, D and the
variant step: 2026-10-05 22:40 → 10-06 07:12 UTC, 65 steps): configuration
C, variant `full`; the readout `docs/learning/ts_transformer/two_tier/readouts/2026-10-06_b5_campaign.zh.md`. Tests:
`tests/test_prior_campaign.py`.

    python learning/run_ts.py prior_campaign --instructions 4dTrajectory/outputs/POOLED/instruction_language/v17_20261013 \
        --executor 4dTrajectory/outputs/POOLED/executor/v22_20261013 --row-interval-s 4 \
        --out 4dTrajectory/outputs/POOLED/prior/<campaign id>

### R61 · `learning/run_ts.py prior_behaviour` — the behaviour check of the prior's code on fixed inputs (prior design §12 B10, B12, B13; D108)

2026-10-05. On the CPU with one thread, as JSON: two steps of training on a fixed synthetic set (the losses), rows said by
the speaker with fixed numbers (words, probabilities), the configuration values a run reads, the first-step runway, the
`constants` loss, the inputs of fixed rows and of a fixed sentence (`inputs.sentence_rows`, without its names and its
given rows — multi-aircraft control D232, 0 in stage B, the user 2026-10-25; a real-format flight key, landings counted
in the 30 min before its rows, its own between two rows), the shared closed-loop step on a straight
flying stand-in (each aircraft its own landings), the selection (`left_out`, `kept`, `side`) over every rule, outcome and
mark, `prior_select`'s rules at their edges, the campaign's plan of a fixed record, free generation's draw, and the
campaign's settings — every number as its float's hex. Reads only the artefact's spec, its first airport's candidates and
finals and its day split. The campaign compares it at its start and on each resume (since 2026-11-16; before each step until then) (results of different code are compared once the code
behaves the same on fixed inputs, never by an equal commit). 2–3 s. Tests: `tests/test_prior_campaign.py`.

### R62 · `learning/run_ts.py prior_training_export` — the Training sets of stage B: a free-generation readout's flights flown again (prior design §12 B6; D109, D127)

2026-10-05 (the archived v3 export is R13). From one written free-generation readout (refused before any file is read when
it holds no `readout.json`) and its prior: `--per-airport` flights of each airport drawn with `--seed`, each with stage A's
flight payload (`training_sets.split_flights` at the prior's Δ: the observed track, the open-loop and the closed-loop
sentence) and every sentence the prior said, flown again through the start and refused unless it gives the readout's
states within the executor conformance's bound and its outcome; its words, flown track (unrounded, D127), attitude,
crossing, DA check, the probability of "go-around" and the blocked words of each row; each candidate's region, glidepath
lower edge, DA and entry height. A val readout is exported only when the prior's written claim names it
(`checkpoint.holds_written_claim`, D109): its set's `validationClaim` names it, and only that set holds val flights.
Writes `<root>/<airport>/training/<set-id>/sample.json` (`aeroviz-training-prior-sample-v3`) and its entry in
`index_prior_v2.json` (`aeroviz-training-prior-index-v2`), beside stage A's index, never over a listed set; from a clean
tree unless a smoke. The live segment of a prior sentence is the backend's `POST /autopilot/prior-segment`
(`apps/aeroviz_backend/autopilot_segment/prior.py`): refused past the executor's bound from the written track or at another
outcome or end cycle (D127); a claimed set flies on a second stage-A service of the sealed readings, only with its readout
written. Published 2026-10-06: `prior_fold_C_<airport>_20261006` (the five folds) and `prior_base_val_20261006`
(intent `prior_sets_20261006`), 1.2–1.9 MB a set, 1–3 min a set on the CPU; 40 sentences flown live within 4e-9 m. A set
written after the frontend's dev server started is served as HTML until the server restarts. The frontend's fixtures
(`apps/frontend/src/data/__tests__/fixtures/stage_b/`) are written by this code (`AEROVIZ_WRITE_FIXTURES=1`). Tests:
`tests/test_prior_training_export.py`, `apps/aeroviz_backend/tests/test_prior_segment.py`.

    python learning/run_ts.py prior_training_export --readout <prior_free_generation dir> --set-id <id> --name "<name>" \
        [--per-airport 10]

- **Every Training export takes a required `--name`** (2026-11-14, the user; stages A, B, C and D): the set's name on
  the Learning view's chooser, given by whoever exports it — what tells the set apart, in words, no ID or path
  (`labeller.training_files.add_set_name_argument`). It is written as the index entry's `name`; an export whose name a
  set of the index already has is refused (`TrainingFiles.require_writable`). A set written before names has none and
  the view names it from its data (frontend display audit DA29).

- **A set's model carries the prior's own settings** (2026-11-14, frontend AV64): ``model.settings`` =
  `prior.checkpoint.trained_settings` of the run's ``config.json`` (``model``, ``training``, ``parameters``). The title
  names no stage ("base model (…)").

### R64 · `learning/run_ts.py post_ceiling` — how many select windows a campaign's model lands at all, each spoken many times (stage C's requests P48)

**2026-11-06: this runner is `campaign_ceiling` (R87), stage C's and D's in one; `post_ceiling` is deleted.** The text below is the record.

2026-10-07. The ceiling readout: each model of a post-training campaign reads the selection readout's 1,000 select
windows `--draws` times (`--models`: `start`, or a round). Draw 0 uses the readout's own numbers, so a round's draw 0
must give that round's `round.json` readout: the runner checks this before its other draws and stops by name if not.
Draw d uses `readout_numbers(seed, place, d)`. Writes `config.json`, `model_<model>.json` (each window's outcome and
reward for every draw; in all and by airport, the share landed in at least one of the first n draws, n = 1, 2, 4, …, N,
the best reward of the first n, the windows never landed and those lost to separation in every draw) and `summary.json`
(the curves; how the windows never landed overlap between the models), schema `ts-post-ceiling-v1`. The curve's
flattening is the most that sampling the model reaches, a lower bound of the setting's ceiling. Select days only, never
val; the campaign's paths through `inputs_here`; the closed loop's and the edges' checks first; a clean tree unless
`--smoke`; into a new directory; `--speak-workers` reads the batches in worker processes (the same ends). About 0.28 s a
window in one process. Tests: `tests/test_post_ceiling.py`.

    python learning/run_ts.py post_ceiling --campaign 4dTrajectory/outputs/POOLED/post/<campaign id> --models start 6 13 \
        --draws 32 --out <a new directory> [--speak-workers 4]

2026-10-21: the readout's logic is shared with stage D's ceiling (`multi_ceiling`, R77) through `CeilingStage`; a row
is a commanded aircraft of a window (stage C: the window); `model_<model>.json` adds `rows` and the share landed and
lost in each window's best draw among the first n (`best_draws`; of stage C the same as the share landed in at least
one draw). Draws go through `round_readout.selection_read` (the readout's read of both stages, with the draw).

### R65 · `learning/run_ts.py post_train` — stage C's post-training campaign: branch training (D94) or the landed sentences (P49)

**2026-11-06: this runner is `campaign_train --stage C` (R87); `post_train` is deleted, and `--method` and `--group-weight` with it (standard GRPO, the spread).** The text below is the record.

**2026-11-04: `--method branch` (D94; `--segment-only`, `--branch-every-s`, P55), `--method landed` (P49) and
`--method value` (D171, D173) and their options are ARCHIVED**;
`--method` is `grpo` (D221). Stage D's `multi_train` keeps only `grpo` too (its branch, backward-search, points'-values,
minority-side, screen and on-policy options archived with them). The text below is the record.

2026-10-07. One campaign of rounds in windows of recorded traffic, one commanded aircraft each (post-training §2, §8
C10, C14, C16, C17). `--method` (required, a setting of the campaign):
- `branch` (C10): each window spoken, then K continuations at its branch points, and the groups whose rewards differ
  learned with the clipped surrogate;
- `landed` (P49): each window spoken `--continuations` times, its best landed sentence kept, and the kept words
  learned (their negative log-likelihood).
- `value` (D171, C22): each window spoken one time (`--continuations 1`), every sentence a sample; a value network V
  (a copy of the start model with a token part of its own: the recorded aircraft's future at +30/60/120 s and the
  time to their landing, and the time left, read only by V) gives each row its advantage (GAE, λ 0.95); V trained
  beside the model (`--value-lr`), alone for the first `--value-warmup` rounds; V kept in `round_<r>/value.pt`
  (`ts-post-value-v1`), written before the checkpoint, never read by a readout or a start.
  `--advantage-centering` (D173, C23): the round's mean advantage taken off each counted row (the targets kept);
  `--value-epochs N`: V steps in the round's first N passes only (default: every pass).

Both keep the pull toward the base and the data term, and each round ends with the selection readout and a
checkpoint.
- The start is the base with zero-output traffic modules, or a round of another campaign (`--start-campaign`,
  `--start-round`; D162: a seed other than the source's); `--start-traffic new` (2026-11-23, setting
  `start_traffic`, default `kept`) takes that round's prior alone with new zero-output traffic modules of the
  campaign's seed (`traffic_attention.load_prior`): the start of a new set of traffic features (`post-edges-v2`).
- `--shortfall-credit rows` (2026-11-26, D325; setting `shortfall_credit`, default `tied` = D301's term): the margin
  shortfall row by row in every group (design `training.md` §5, `post.branches.row_shortfall`), only with
  `--shortfall-margin` and `--group-weight equal`; the batch records add `shortfall_rows` (the measure's sums and the
  cuts), the groups file every group with a row advantage, the rollouts each run's `shortfall_rows`.
- `--shortfall-margin`, `--shortfall-weight`, `--waste-weight`, `--waste-margin`, `--waste-reference`, `--waste-cap`
  (2026-11-23; the settings of the same names, stage D's flags, one definition `arguments.add_tied_arguments`; every
  default the behaviour before them): the margin shortfall and the spacing waste of a tied group, as stage D's D301 and
  D277/D282/D298. With a margin or a waste weight the batch records hold `outcome_push` and the waste's sums, with a margin the
  shortfall's, at weight 0 too, so a
  campaign of weight 0 measures the weight ($\lambda = \rho\,S_{\mathrm{out}}/S$, design `training.md`); a weight
  writes the tied groups whose term differs to the groups files beside the informative ones. Those groups add updates
  to a round (each update `--update-groups` groups, each with its `--data-sentences` of the data term), so a weight
  also raises a round's optimizer steps; the weight's formula weighs only the advantage (each round's `update_rows`
  show the count).
- A resume continues from the last checkpoint and may raise `--rounds` (D157) and change `--cpu-batches` /
  `--cpu-period` (D191, below; its entry holds the rule before and after). A round left half done keeps its done
  batches (D185, C27; stage D's `multi_train` alike): each batch writes its files and then `record_<k>.json` (its
  record, its windows, its launch's commit as information, the kind of device), each under a temporary name renamed
  when complete; a resume reads the done batches back and speaks the others, and refuses by name done batches of
  another draw, or spoken on another kind of device than this launch's rule gives the batch (multi-aircraft control
  D191, below). `--restart-round` moves the round aside as `round_<r>.aborted-<UTC>`
  instead. On changed code choose one: `--restart-round`, or keep the done batches after `window_behaviour` (R68) on
  the code before and after.
- `--speak-workers` speaks the batches in worker processes, measured against the host's and the GPU's memory before
  the first round (O15). The measure is kept in `campaign.json` (`measures`); a later launch on the same devices with
  at most the workers it admitted reads it and checks only the memory free now (seconds, D167, C18); a record without
  one, or more workers, measures again. Each launch's entry names the measure it read (`fit`).
- `--select-seed`: the selection readout's windows and numbers, apart from `--seed` (C10's: 1337), so that a campaign
  from a round reads its source's select windows.
- `--clip-norm` (D168, C19): each update's gradient clipped to that norm before the optimizer's step; left out, not
  clipped (the behaviour before it; a record without the setting reads so). `round.json`'s pass gives the updates'
  gradient norms before the clip (mean, largest) and the share clipped.
- `--epochs` (D169, C20): the passes over a round's groups (default 1, the behaviour before it), each in its own order
  (the first the round's numbers, the others children of them), every pass's ratio against the model at the round's
  start; `round.json`'s pass gives the means over every pass and each pass's (`passes`).
- `--branch-every-s` and `--segment-only` (D170, C21; branch training only): the branch points' interval (default
  120 s, a whole number of Δ rows) and a group's advantage counted only up to the next branch point (default: to the
  event).
- `--front-attention copied|merged` (multi-aircraft control D190 (2), a setting): how a window's copies read the
  front of the speaker's cache they hold once — copied back a layer at a time (the default, bit for bit the code
  before) or read once for them all (no copy; the last bits of the attention may move).
- `--cpu-workers N` with `--cpu-batches B --cpu-period P` (multi-aircraft control D191; the two last are settings, by
  default 0 of 1; a resume may change them, the user 2026-10-10): N speaking workers on the CPU (one thread each) beside
  the workers on the speak device; of every P batches of a round, by index, the first B are spoken on the CPU, the
  others on the speak device, each device's workers taking its batches in order; the selection readout is read on the
  speak device alone, so every round's readout is read on one device whatever rule spoke the round. The fit counts two
  budgets: the GPU's (its workers and the pass), the host's (every worker's host memory, a CPU worker's whole peak); a
  launch measures one CPU worker besides (a recorded measure without one measures again). Refused by name: CPU batches
  without CPU workers or the reverse, CPU workers beside a speak device that is the CPU.
  `post_ceiling` (R64) and `post_diagnose` (R66) read any campaign on the speak device alone, as its readout was read.
  (2026-11-07, R87: stage D's CPU workers are sized by the program; `--cpu-workers` is stage C's only.)
- Stage D's `multi_train` and `multi_profile` take `--draws-together N` (multi-aircraft control D239; default 1): standard
  GRPO's draws flown N in one loop, the same words and outcomes, floats within the executor's bound; a process option,
  the profile records it and a campaign refuses a profile of another value; each batch record holds it.
  `window_behaviour` (R68) takes it too, recorded beside its inputs. `--copy-rows N` (D239; default: all of a draw's
  D236 copies in one loop) holds the copies in host memory and flies them in loops of at most N rows, the same values;
  recorded, profiled and refused like `--draws-together`. Both are defined once (`multi_process.PROFILED_PROCESS`).
  (2026-11-07, R87: a campaign and a validation take both from the profile; only the measuring runners take them.)
- Stage D's `multi_train` takes `--front-attention`, `--cpu-workers`, `--cpu-batches` and `--cpu-period` alike; its
  workers are sized from `--profile` (`multi_profile`) and, with CPU workers, `--cpu-profile` (a `multi_profile
  --speak-device cpu` of the same inputs and settings). D200: without `--start-campaign`/`--start-round` it starts
  from the base, its traffic shape `--traffic-hidden`/`--traffic-heads`; `--branch-every-s` and `--segment-only`
  (the grid only) as stage C's P55, a group's credit ending at the varied aircraft's next branch point. D217 (with
  `--branching backward`/`majority` only; each default D182's): `--search-points` (candidate points at most),
  `--judged-after-s`, `--fine-point`/`--no-fine-point`, `--common-cut` (every sentence of a group counted up to the
  event + the judged span). D218: `--start-campaign` may name a campaign of stage D; its round starts the new one as
  trained (a new seed, the same `--joint-heads`; D240: a round of version 1 may start version 2, its module at zero). D219 (each default the behaviour before it): `--clip-norm` (each
  update's gradient norm), `--dual-clip` (c > 1, the surrogate's dual clip), `--select-seed` (the readout's windows and
  numbers, so that campaigns of other seeds read the same windows); each update's row in `round.json`'s
  `pass.update_rows`. D220: `--point-values` (with `--branching backward`/`majority`, `--no-fine-point` and
  `--group-weight equal` only; profiled): every point tried flown to its window's end, the first sentence credited by
  the points' values, one unit a search in `groups_<k>.pt`; a batch's record adds `valued_units` and `point_values`.
- A clean tree unless `--smoke`; formal runs from a detached run worktree (D163).
- Writes `campaign.json` (`ts-post-train-v1`) and, for each round, `round.json` and `checkpoint.pt`
  (`ts-post-checkpoint-v2`; v1 read as v2, multi-aircraft control D276).
- The round and its speakers are in `campaign/round_loop.py` (its steps in `campaign/round_*.py`) and
  `campaign/speaker_workers.py`, shared with
  stage D's runners (not runners).
- Tests: `tests/test_post_train.py`, `tests/test_round_loop.py`, `tests/test_speaker_workers.py`,
  `tests/test_post_landed.py`.

    python learning/run_ts.py post_train --method landed --prior <base> --instructions <artefact> --executor <spec> \
        --windows <census> --out 4dTrajectory/outputs/POOLED/post/<campaign id> --rounds 6 --continuations 8 \
        --start-campaign 4dTrajectory/outputs/POOLED/post/post_train_20261006 --start-round 8 --seed 2024 \
        --select-seed 1337 --update-groups 16 …   # the readout's seed: C10's select windows and numbers

### R67 · `learning/run_ts.py window_list` — a list of select windows chosen by one rule from per-window readouts (post-training D176)

2026-10-08. A window list (`post/window_lists.py`, `ts-window-list-v1`, C25): the select windows whose outcome is one of
`--outcomes` in any of the reads given, or with `--all` in every one. Reads: `--diagnose DIR READ` (a D175 readout,
R66: its `per_window.jsonl` lines of read `on` or `off`) and `--ceiling DIR MODEL` (a D161 readout, R64: draw 0 of a
model), any number of each. Every read must index the same selection windows (the same windows in the same places
under the same select seed and windows an airport), refused by name otherwise; a ceiling's selection is its campaign's
`campaign.json` beside it. Writes, into a new directory, `list.json` (stage C; the select windows only, none moved out
of the split; each window's place, airport and identity — flight, `row0_s`, kind — and, as information no reader acts
on, each read's outcome and D175's fields; the reads by path and sha256) and `SHA256SUMS`; read-only. The Training
export takes a list (`--windows`, D176 (3), frontend F5) and finds each window by its identity, not its place. Stage D's
reads (`--multi DIR`, R73) are archived 2026-11-04. Since 2026-11-13 (the user: a
failure-window set of D303) `--ceiling` also reads stage D's ceiling readout (R77, `ts-multi-ceiling-v1`): a window is
chosen when any of its commanded aircraft had one of the outcomes in draw 0; the list is of stage D (identity: the
anchor's flight, `row0_s`, span; selection: the campaign's readout seed, windows an airport, spans; each read's outcomes
one an aircraft); a stage D read beside a stage C read is refused by name. Tests: `tests/test_window_lists.py`.

    python learning/run_ts.py window_list --diagnose 4dTrajectory/outputs/POOLED/post/<diagnose id> on \
        --ceiling 4dTrajectory/outputs/POOLED/post/<ceiling id> start --outcomes lost_separation \
        --out 4dTrajectory/outputs/POOLED/post/<list id> [--all]

### R68 · `learning/run_ts.py window_behaviour` — the window loop's behaviour on fixed inputs, stages C and D (multi-aircraft control D181, D183, D186; post-training D185)

2026-10-09. The check that code before and after a change behaves the same (root `CLAUDE.md`: never by an equal commit),
which D181's one-off script did for items 58–60. From a campaign of stage C or D (standard GRPO, D221;
since 2026-11-04 stage D's of D232's windows too; `--campaign`, by its schema; its inputs' checks first), on the CPU with one thread: the model of `--model-round` (default the start), round
`--draw-round`'s draw (default 0) — of each span its first batch, at most `--windows` of its windows, spoken by the
stage's own batch speaker (groups written to a scratch directory, not kept) — and the first `--readout-per-span`
(default 4) selection windows of each span read by the stage's reader in its batches. Writes `behaviour.json`
(`ts-window-behaviour-v1`) into a new directory: digests (sha256) of each first-pass end, each branch group, the windows
spoken again and differed (of a campaign whose points are found backward, D182: the groups' depths and the search's
counts too), and each readout window's read; the commit as information. `--against` another record:
the parts that differ named, exit status 1 when any does; refused for records of other inputs. Run the same command
on a checkout of the code before (a detached worktree) and after. Stage C's seg60 round 5 and stage D's MC6 start took
about 5 + 10 min. Tests: `tests/test_window_behaviour.py`.

    python learning/run_ts.py window_behaviour --campaign 4dTrajectory/outputs/POOLED/multi/multi_train_20261009 \
        --out <a new directory> [--model-round N] [--windows W] [--against <another behaviour.json>]

### R76 · `learning/run_ts.py multi_window_census` — the census of D232's windows, for the user's counts (multi-aircraft control D232, MC19, O29)

2026-10-18 (MC19). For each split (`--splits`, train and select; never val), each span (`--spans-min`, 5, 10 and 20) and
each of stage C's kinds (`--kinds`: real, A, D, B, compressed): every flight with a closed-loop sentence at Δ as an
anchor (or `--sample N` of each airport, seed 1337, stated in the record), its kind's window built by stage C's code
with stage C's ranges (`traffic_windows.kinds.kind_window`, the window's numbers from the seed, the span, the kind and the anchor's
place), its commanded aircraft chosen on that window's scene with the aircraft in the air at t0 taken over
(`traffic_windows.multi.aligned`, the start's reasons `autopilot.start.Start.not_taken_over`). By split, span and kind: the
anchors, those whose kind admits no window (`no_window_of_kind`: A without a flight far enough, D without an aircraft
ahead), the windows left out (D113 at each commanded aircraft's start) by the anchor, a taken-over or a joined aircraft,
and of the windows kept `multi.census.takeover_summary`: the commanded and taken-over aircraft a window, the given rows
of each taken-over aircraft, a window's steps before t0, its commanded aircraft squared, and the aircraft in the air at
t0 left recorded by reason (`no_sentence`, `no_time_left`, `said_rows_end`, `go_around_in_force`). Writes `census.json`
(`multi-window-census-d232-v1`; each split kept as it is done) into a new directory outside `4dTrajectory/outputs/`.
The closed loop's and the executor's checks first. On select, 20 anchors an airport (100 anchors, all three spans and
five kinds): about 5 minutes, one thread. No criterion is applied.
### R77 · `learning/run_ts.py multi_ceiling` — how many commanded aircraft of a stage D campaign's select windows a model lands at all, each window spoken many times

**2026-11-06: this runner is `campaign_ceiling` (R87); `multi_ceiling` is deleted.** The text below is the record.

2026-10-21 (the user, D235's plateau: "跑完这段再诊断"; no logic written twice for stages C and D). `post_ceiling`'s
readout (R64) with stage D's parts (`multi_ceiling.STAGES_D`): a campaign of either version and either window rule; a
round's model (`multi_round.round_model`) or `start` (`Stage.start`); each commanded aircraft its own numbers of each
draw (`multi_readout.readout_numbers`); draw 0 of a round checked against its `round.json` with stage D's sums
(`multi_readout.selection_summed`), stopped by name otherwise. A row is a commanded aircraft; `model_<model>.json` holds
`rows` (window, place in it), each row's outcome and reward of every draw, and in all and by airport the share landed
in at least one of the first n draws (each aircraft at its own best draw) and the share landed and lost in each window's
best draw among its first n (`ceiling.best_draws`: the draw with the most of its aircraft landed, the first of
those) — what one draw's words for all its aircraft reach. Schema `ts-multi-ceiling-v1`; each runner refuses the other
stage's campaign by name. Select days only; the checks first; a clean tree unless `--smoke`; every batch on `--device`
(`--speak-workers`). Tests: `tests/test_multi_ceiling.py`, the readings in `tests/test_post_ceiling.py`.

    python learning/run_ts.py multi_ceiling --campaign 4dTrajectory/outputs/POOLED/multi/<campaign id> --models 27 --draws 8 \
        --out <a new directory> [--speak-workers 3]


### R80 · `learning/run_ts.py prior_sizes` — the size comparison: the folds of the configurations given, at the first seed (prior design §5, O32)

2026-10-25 (the user: the paper's size table, A–E, on the folds of B21). `prior_campaign`'s steps of a fold
(`fold_steps`: the training run, then the free generation at the held-out airport) for each configuration of
`--configurations` (§5's, `prior_choice.CONFIGURATIONS`, in the order given), seed 1337, on the five folds; no second
seed, no choice, no base. `prior_campaign`'s campaign otherwise: the behaviour check and the conformance checks once a process (R61, since 2026-11-16), the steps
started early, a clean tree unless `--smoke`, resumable (the record refuses other configurations). `--beside <a
prior_campaign campaign>` (B21): refused at the start unless its artefact and executor (by directory name) and row
interval are that campaign's, and its behaviour check gives that campaign's start answer apart from the settings'
configurations (compared on those both define), and the data identity (`artefact_identity`) is that of its C's folds in every entry but `landings` (D63: not written, not
compared). Writes `campaign.json` (`ts-prior-sizes-v1`: `prior_campaign`'s record, the configurations, `beside` and the
identity), the folds, `logs/` and, when every step is done, `sizes.json` (`ts-prior-sizes-scores-v1`: each arm as
`prior_choice.arm_score` reads it — score, folds, parameters — refused unless every arm read the record's identity). One campaign at a time: two D folds at once took 61–78 s an
epoch each against 37 s alone (2026-10-25). No criterion is applied. Tests:
`tests/test_prior_campaign.py`.

    python learning/run_ts.py prior_sizes --instructions 4dTrajectory/outputs/POOLED/instruction_language/v19_20261014 \
        --executor 4dTrajectory/outputs/POOLED/executor/v24_20261014 --row-interval-s 4 --configurations A B \
        --beside 4dTrajectory/outputs/POOLED/prior/prior_b21_20261014 --out 4dTrajectory/outputs/POOLED/prior/<campaign id>

### R81 · `learning/run_ts.py closed_loop_rules` — the closed-loop reading under a correction rule, on a drawn sample (C38)

2026-10-31 (the user: the relabel arms B, C and D′, D′ first on a small sample). The drawn flights of one split
(`--split` of `READ_SPLITS`, `--per-airport`, `--seed`; the closed-loop runner's groups) read in closed loop at one row
interval (`--row-interval-s`) by an executor spec under the correction rule of the options (`corrector.CorrectionRule`:
`--no-overshoot-flip`, `--start-rate`, `--lateral-lead-extra-s`, `--end-within`; the defaults the rule of the stored
artefacts), and what they say and fly: the landed share and the outcomes, the refusals by reason, the heading, bank and
angle reversals a minute (`window_loop`'s counts, as `Turns`), the mean |bank| and the share of rows banked above
5°, the lateral error at the last said row (p50 / p95). A measurement: nothing is written into the artefact; the numbers
go to `--output` (never over a file). Tests: `tests/test_closed_loop.py` (`readout`, the val refusal).

    python learning/run_ts.py closed_loop_rules --split select --per-airport 100 --seed 2026 --row-interval-s 4 \
        --instructions 4dTrajectory/outputs/POOLED/instruction_language/v19_20261014 \
        --executor 4dTrajectory/outputs/POOLED/executor/v24_20261014 --no-overshoot-flip --start-rate commanded \
        --output <file>.json

### R82 · `learning/run_ts.py prior_holdout` — every size with its own learning rate on one holdout, and the choice (prior design D261)

2026-11-01 (the user: the base after the relabel B2). For each configuration of `--configurations` (§5's): its
learning-rate range test (`prior_train --lr-range-steps 300 --lr-range-low 1e-6 --lr-range-high 10`:
`train.learning_rate_range`, from the initial weights, the run's seed and batches; `train.range_choice`, the learning
rate at the smallest smoothed loss / 10) → `<c>/lr_range/lr_range.json` (every step's learning rate and loss, the rule,
the choice); then its run on the train days of every airport (no held-out airport) at that learning rate,
`--schedule cosine --max-epochs 120 --patience 120` → `<c>/s1337`; then the two configurations of the best select
losses again at the seed 2024 → `<c>/s2024`. `prior_campaign`'s campaign otherwise: the behaviour check before each
step (R61), the steps started early, a clean tree unless `--smoke`, resumable (`ts-prior-holdout-v1`: the record
refuses other configurations or settings). When every step is done, `choice.json` (`ts-prior-holdout-choice-v1`): each
run's score (its best epoch's select loss per step), best epoch, epochs, seconds and parameters, refused unless the run
is the one its name says and every run read the same data; the range tests' choices; the seed scale (the larger
difference of a configuration's two seeds); the configurations within twice the seed scale of the best; the chosen
one, the fewest parameters among them (D40), and its run. No val read: the base's is the stage's, after. `--smoke N`:
N sentences of each airport and split, 2 epochs, the whole range test. Tests: `tests/test_prior_campaign.py`,
`tests/test_prior_train.py`.

    python learning/run_ts.py prior_holdout --instructions 4dTrajectory/outputs/POOLED/instruction_language/v24_20261101 \
        --executor 4dTrajectory/outputs/POOLED/executor/v31_20261101 --row-interval-s 4 \
        --configurations A B C D E --out 4dTrajectory/outputs/POOLED/prior/<campaign id>

### R84 · `learning/run_ts.py multi_train` — stage D's campaign, version 2: rounds of standard GRPO in windows in which every arrival is commanded (multi-aircraft control §3–§5, §7, §11 MC4, MC8; D141–D148, D153, D212, D221)

**2026-11-06: this runner is `campaign_train --stage D` (R87); `multi_train` is deleted, and `--window-rule`, `--method`, `--credit`, `--group-weight`, `--readout-devices`, `--batch-squares` and `--c-min` with it.** The text below is the record.

Moved here from the module's docstring on 2026-11-04 (code review §7).

It is stage C's campaign (`round_loop.run_campaign`, the round's skeleton, post-training §9 item 11) with stage D's
parts (`stage_d`):

- **The start** (§5 item 1, D152, D164): the chosen round of stage C's campaign (`--start-campaign`,
  `--start-round`), recorded in the settings as `{campaign, round, checkpoint_sha256}` (`round_loop.start_of`) and
  opened by post-training §9 item 12's one function (`round_loop.round_start`: the bytes, the identity of this base,
  masks, stage C's traffic shape and that round, a formal campaign from a formal one, a seed other than the source's,
  each refused by name; any round done is a start, also of a campaign still running — the user, 2026-11-17, in place
  of D166 item 19's finished campaign and D258's ending first; the start records the round's checkpoint sha256), with the joint module added (`multi.joint`, its output at zero): the start says what the round says; and
  a new optimizer. Or (D200; no `--start-campaign`) the base itself, with
  zero-output traffic modules of the campaign's seed and its traffic shape (`--traffic-hidden`, `--traffic-heads`;
  `round_loop.traffic_model`, D29) and the joint module at zero. Or (D218; `--start-campaign` a campaign of
  stage D) a round of stage D's campaign with the same joint heads, its module as trained (refused by name otherwise,
  `multi_source_campaign`, `stage_d`). The pull is to the base, as in every stage of the post-training. A resume and a
  speaking worker load a state into the model of that shape (stage C's start model of the source campaign's settings,
  or the base's, with the joint module; a stage D source's own shape).
- **The draw of a round** (D146, `draw_windows`): each kind's count in equal parts of the spans L (`--spans-s`,
  `span_counts`); the train days' real windows in a permutation by the seed and the round, each in turn an anchor
  (`traffic_windows.multi.Anchors`) of each kind still short: its span drawn with the round's numbers among the spans of that
  kind still short, its window of that span, and for a compressed one its later aircraft moved toward the anchor by c
  in [c_min, 1) (`traffic_windows.multi.compressed`; a window without a later aircraft has no compressed form); a window left
  out when one of its commanded aircraft opens inside a loss it answers for (`traffic_windows.multi.left_out`), until each
  kind's count of each span is reached; a shortfall of a span is recorded, never silent. The batches hold windows of
  one span, at most that span's `--batch-rows` commanded aircraft (one number a span: a batch's memory grows with its
  ticks too, the user, 2026-10-07, after MC5's profile), and command each flight once (`span_batches`); with
  `--batch-squares` also at most that span's sum of commanded aircraft squared (the user, 2026-10-11).
- **D232's windows** (`--window-rule d232`, `MultiSettings.windows`, MC19; `d146` the draw above; the option is
  required since 2026-11-04, so that no campaign takes D146's draw by default):
  stage C's five kinds, each kind's count of a round `--windows-<kind>` (`--windows-A`, `-D`, `-B` with this rule
  only) in equal parts of the spans; the train's real windows in a permutation, each an anchor of each kind still
  short, its kind's window built by stage C's code with stage C's ranges (`traffic_windows.kinds.kind_window`; c_min stage C's
  `COMPRESSED_C_MIN`), its commanded aircraft chosen on that window's scene with the aircraft in the air at t0 taken
  over (`traffic_windows.multi.aligned`, `takeover_rule`), left out as above at each aircraft's start (`judged_window`;
  `draw_aligned`). The round's record counts besides, by kind and span, the windows of no such kind, the commanded and
  taken-over aircraft, the given rows and the aircraft in the air at t0 left recorded by reason. `--compressed-further`
  (`MultiSettings.compressed_further`, D259; 0 the default): that many windows a round of a sixth group, stage C's
  compressed window with c in [`FURTHER_C_MIN`, `COMPRESSED_C_MIN`) (`FURTHER`, `shaped_window`), in each anchor's
  turn after stage C's kinds. The selection readout reads D232's real windows.
- **The speaking** (`speak_batch`, `grpo_round.sampled_round`, D221: standard GRPO): every window spoken
  `--continuations` times from its start under stage D's rules (`multi.credit.rules`: W the sum, each commanded
  aircraft on its own numbers of the draw, `multi.credit.draw_numbers`) and its loop (`loop_options`: the rule of who
  answers, D145; the window input of each tick, D212), each group's sentences with their windows
  (`whole_windows`), each commanded aircraft one group of its draws. Its record is stage C's
  (`round_loop.speak_round`'s sums of draw 0), its rewards and outcomes those of each commanded aircraft, and the
  outcomes over all draws (`draw_outcomes`). The readout's `go_arounds` and `aircraft` of each span give the
  go-arounds per aircraft that D182 asks to watch. Branch training (D141–D143, D200), the backward search (D182, D192,
  D217) and its points' values (D220), the minority side (D195), the screen draws (D250) and the on-policy steps (D256)
  are archived: their settings stay in every record, accepted only at the values that
  run none of them (`ARCHIVED_SETTINGS`). `--front-attention` (`MultiSettings.front_attention`, D190 (2); `copied`
  the default): how a window's copies read the front of the speaker's cache they hold once.
  No data term (the user, 2026-11-17): weight 0 since D253 and only read as a readout, then deleted with
  `--data-weight` and stage D's `--data-sentences`; `MultiSettings.data_weight` and `data_sentences` keep the values
  every campaign of `ts-multi-train-v3` records (0, 64; `D_KEPT`), the pass gets ``data_term`` False and the context
  opens no data sentences. `--group-weight` (`MultiSettings.group_weight`, D221): each
  group's weight in the pass (`post.branches.GROUP_WEIGHTS`), `EQUAL` the default or `SPREAD`.
  `--credit conflict` (`MultiSettings.credit`, D234; `window` the default): each sentence's reward is its
  aircraft's own and its conflict partners' in its draw (`multi.credit.conflict_rewards`) in place of W; the record
  adds the groups whose aircraft has a conflict partner (`partnered_groups`). `--value-depths-s`
  (`MultiSettings.value_depths_s`, D236; none the default): in a draw with a loss of separation, the points those
  depths before each loss, each with `--value-continuations` copies of its window flown to the end, every commanded
  aircraft on numbers of its own (`multi.credit.value_numbers`); each sentence's advantage row by row by the points'
  values (`grpo_round.sampled_round`, `post.branches.Segmented`); the record adds the windows' draws with points
  (`value_windows`), the points, the copies, the draws whose second speaking differed and the sentences with points.
  `--reversal-weight` (`MultiSettings.reversal_weight` λ_rev, D260, with no values; 0 the default): a group whose rewards
  are all the same and above 0 and whose sentences' reversals differ (the heading and angle words that turn back,
  `post.turns.Turns`) is written besides, each sentence's advantage −λ_rev times its reversals less the group's mean,
  weight 1 (`post.branches.Group.reversal_advantages`). In each campaign λ_rev goes with (`reversals_read`), λ_rev = 0 too, the
  record adds those groups (`reversal_groups`), their sentences (`reversal_sentences`), Σ|reversals − mean| over
  them (`reversal_deviation`) and Σ|advantage × weight| of the informative groups (`outcome_push`): λ_rev times the
  third over the fourth is the round's reversal push against its outcome push.
  `--waste-weight` (`MultiSettings.waste_weight` λ_waste, D277, with no values; 0 the default): a group whose rewards are all
  the same and above 0, whose aircraft landed in every draw and whose spacing wastes differ (`multi.spacing`: the
  lateness of a landing against its record that its leader does not force, s) is written besides, each sentence's
  advantage −λ_waste times its waste less the group's mean, added to the reversal term, weight 1
  (`post.branches.Group.tied_advantages`). In each campaign that reads the reversals, λ_waste = 0 too, the record adds those
  groups (`waste_groups`), their sentences (`waste_sentences`) and Σ|waste − mean| over them (`waste_deviation`): λ_waste
  times the third over `outcome_push` is the round's waste push against its outcome push. Not profiled
  (`multi_profile` refuses it by name).
  `--late-weight` (`MultiSettings.late_weight` λ_late, D280, with no values; 0 the default): a group whose rewards are all
  0, whose aircraft lost separation in every draw and whose times to the loss differ (`Sentence.lost_s`: from its first
  predicted step to the step of the loss, s) is written besides, each sentence's advantage +λ_late times its time less the
  group's mean, weight 1 (`post.branches.Group.late_advantages`). In each campaign that reads the reversals, λ_late = 0
  too, the record adds those groups (`late_groups`), their sentences (`late_sentences`) and Σ|time − mean| over them
  (`late_deviation`): λ_late times the third over `outcome_push` is the round's later-loss push against its outcome push.
  Not profiled (`multi_profile` refuses it by name).
  `--shortfall-margin` and `--shortfall-weight` (`MultiSettings.shortfall_margin` k, `shortfall_weight` λ_m, D301; both
  0 the default): with a margin above 0 the loop counts each commanded aircraft's margin shortfall of its draw
  (`campaign.window_loop`'s module docstring: at each judged step the largest (1 + k) − margin of the pairs it answers
  for, times the instruction interval; the whole band from its loss to its record's end; shares of the minimum × s), and
  the record adds the tied groups whose shortfalls differ and whose aircraft landed in every draw or lost separation in
  every draw (`shortfall_groups`),
  their sentences (`shortfall_sentences`) and Σ|shortfall − mean| over them (`shortfall_deviation`): λ_m times the
  third over `outcome_push` is the round's shortfall push against its outcome push. With a weight above 0 (needs no
  values and a margin) those groups are written besides, each sentence's advantage −λ_m times its shortfall less the
  group's mean, added to the group's other tied terms (`post.branches.Group.shortfall_advantages`). Not profiled
  (`multi_profile` refuses both by name).
  `--replay-windows` (`MultiSettings.replay_windows` N, D302; 0 the default): round r above 0 flies, after its own draw,
  at most N windows of round r − 1's own draw with a commanded aircraft failed in one or more draws (the batch and round
  records' `unlanded`, written by every stage D campaign; `campaign.multi_replay`), rebuilt from their stored records;
  the draw's record adds `replayed`. A round above 0 of such a campaign is drawn only with the campaign's directory
  (`window_behaviour`, `multi_speed`, `multi_profile` and the workers' measure draw round 0). Not profiled
  (`multi_profile` refuses it by name).
- **The pass** (D219, the user, 2026-10-17; each default the behaviour before it): `--clip-norm`, each update's
  gradient clipped to that norm (stage C's D168, `post.loss.passes`); `--dual-clip`, the surrogate's dual clip
  (`post.loss.update_step`); each update's row in the round's pass record (`update_rows`, a list a pass: its
  gradient's norm, its words, surrogate and pull, its largest ratio, gradient weight r·|A| and |A|, and the words the
  dual clip held; `post.loss.update_row`).
- **The selection readout** (§5 item 2, `selection_windows`, `read_batch`, `selection_readout`): at most
  `select_per_airport` real windows of each span of each airport of the select days, their anchors in an order drawn
  once with the readout's seed (D146's rule; `MultiSettings.readout_seed`: `--select-seed`, D219 (3), or the seed),
  the first pass only, each aircraft with its own numbers of that seed (the same every round). By
  airport, span and kind (each with its `all`): the
  windows, the commanded aircraft, W per aircraft (`reward_mean`) and per window, the outcomes, the go-arounds, the
  silent aircraft, the rows of the speed-word mask, the faulty points (post-training D114), and the losses of
  separation by pair (`traffic_windows.answering.PAIRS`; judged again on the states flown, `multi.census.flown_positions`, the
  census's rule). No criterion is applied (D7).
- **The identity** (§7 row 3): `MULTI_CHECKPOINT_SCHEMA`, the start's identity (`start_identity`), the procedure masks,
  the seed, the spans and their counts (`span_counts`), the kinds and c_min, the joint module's shape, the windows' rule,
  and the count of its rounds (each round's windows are its `round.json`'s, `window_record`; a stored identity that
  listed them is read as their count, `round_loop.held_identity`).
- **The joint module** (D153, D212; `--joint-heads`, required, `MultiSettings.joint_heads`): the module beside each
  layer's traffic attention (`multi.joint`, its output at zero at the start; its parameters at the traffic learning
  rate). It reads the other commanded aircraft's hidden states, which hold their words in force already, so there is no
  token part (D265).

THE CHECKS, as stage C's: the closed loop's (D69, with the labeller's and the executor's) and the edge features' (D104).
A formal campaign (not `--smoke`) runs from a clean checkout (a run worktree at the merged commit, outline D163; its
intent is written by hand before the publication, not checked here), on stage B's formal base, from a formal campaign
of stage C or from the base. Its campaign record is `MULTI_CAMPAIGN_SCHEMA`, resumable as stage C's (`round_loop.open_campaign` with stage
D's format and reader). Its speaking workers (`--speak-workers` above 1) are sized from stage D's profile of these
inputs and settings (`--profile`, `profiled_fit`: the profile's measure with its margin and the memory free now, each
worker's GPU capped at its share), never measured before a run (the user, 2026-10-07); `--speak-device` puts them on
a device of their own, e.g. the CPU beside the pass on the GPU (D180; by default the campaign's `--device`).
The executor is C++ and flies in the host's memory whatever the speaker's device (`executor.executor`; until
2026-11-02 `--executor-device` chose its device, multi-aircraft control S1).

    python learning/run_ts.py multi_train --prior <the base> --instructions <A34's artefact> --executor <its spec> \
        --windows <stage C's census: its edge reference> --start-campaign <stage C's campaign> --start-round <r> \
        --out 4dTrajectory/outputs/POOLED/multi/<campaign id> --rounds … --spans-s 300 600 1200 --c-min …         --batch-rows 64 48 24 (every count given)
    (from the base, D200: --traffic-hidden 64 --traffic-heads 4 in place of --start-campaign and --start-round)

The readout also gives the time the aircraft take (§5 item 4, O18; `multi.timing`): each landing's delay against its
record (p50, p90), the spacing at the threshold of successive landings on one runway (p1, p5, p50) beside the records' of
the same windows, and the pairs landed in the recorded order. The validation readout is `multi_validation`.

### R85 · `learning/run_ts.py baseline_train` / `baseline_evaluate` / `baseline_profile` — the position-only baselines (C39, L34)

2026-11-06. `baseline_train --model {patchtst,itransformer,maiformer} --artefact <instruction artefact> --out <new dir>`
trains one baseline on the train split and keeps the epoch with the lowest select loss (every other `BaselineConfig`
field is a flag of its name). Before the first epoch it runs one training step on the costliest batch (the
`batch_scenes` scenes with the most agents); on CUDA it refuses to start when that step's peak memory exceeds the free
GPU memory less 10 %. Writes `checkpoint.pt` (`ts-baseline-checkpoint-v2`), `record.json`, `log.txt`.

- Scenes: an airport's aircraft at one UTC anchor time with `history_rows` rows up to the anchor (members, C39); a
  member with `future_rows` rows after it is scored. 9 + 8 rows at 2 s (the user, 2026-11-06: the history is the
  two-tier model's 16 s observation, each prediction as long as it); PatchTST patches 4 rows at a stride of 2.
  `record.json` `data.<split>` counts the scored windows, the context-only members and the aircraft in the air with
  too short a history (`history_short_flight_anchors_not_in_scenes`).
- Epoch `k` trains the anchors whose step number is `k` modulo `train_anchor_stride_s / step_s` (5 by default), in a
  shuffled order; so every 2 s anchor is trained once in five epochs.
- Sizes (the user, 2026-11-06): the two-tier base model's — D 128, 4 layers, 4 heads, feed-forward 512 (B22 arm A,
  985,005 parameters), MAIFormer's §III-C fairness rule applied to the model under test; PatchTST 798,348,
  iTransformer 795,656, MAIFormer 3,189,992 parameters (its agent attention is 3 · D wide); MAIFormer's decoder halves
  from D to 32.
- Schedule (MAIFormer §III-B, for all three): Adam 1e-4, × 0.1 every 50 epochs, at most 300, stop after 10 epochs
  without a lower select loss; batch 256 scenes; loss the MSE of the displacements in km in the relative frame
  (`baselines/frame.py`, C39), each agent once. The select
  loss (the same MSE on every select anchor, one step from the observed history) chooses the epoch; it is the training
  objective, not an evaluation.

`baseline_evaluate --checkpoint <run>/checkpoint.pt --like <a prior_free_generation directory> --out <new dir>` rolls
the checkpoint from the readout's flights, at their first predicted steps, for their time limits
(`autopilot.start.Start` without checks: its start rows and labelled lengths; `replay.time_limit_s` with the
readout's executor spec's timeout factor, to the last 2 s row within it; no go-around
time), 8 rows a step (`baselines/rollout.py`; MAIFormer with the recorded traffic, C39), and judges every track
(`data_pipe/track_judge.py`): states from the positions (central differences of the chart, made physical by
`data.channels.states_from_channels`; V a ground speed, ψ, γ; the load factor
of a coordinated level turn; the scenario's mass), `judge.outcome_of_track` with the executor's events, R the landed
runway, G false, an approach crossing the evaluation's verdict with the speed plus the METAR headwind at the crossing's
UTC (`CrossingWind`, evaluation EV23); and its separation from the recorded traffic at each Δ step as stage C judges a
commanded aircraft (`track_judge.separation_loss`, C39). One track a flight: the baseline is deterministic. A val readout is read only
when the prior's written val claim names it (D85); the artefact must be the checkpoint's (sha256 of `signals.json`);
`--smoke` from a tree with changes, never on a val readout. Writes (`ts-baseline-rollout-v2`) `config.json`, `rows.jsonl` (a flight: outcome, end row, crossing, side,
stratum, ADE / FDE, its first loss of separation or null), `summary.json` (`baseline_records.tally` by the prior's
selection's sides, airport and stratum: each outcome, the landed share, the flights with a loss of separation and their
share, ADE / FDE median and mean; `evaluation_agreement`: the flights whose judge outcome and
record verdict differ), and `records/` (stage A's record format, `executor_records.write_batch`; ADE / FDE on the
common physical-time grid, `common_physical_time_flight_metrics`) with `records/evaluation_report.json` (`python -m
evaluation --computed-speed-is-ground-speed`; its wind is read at the record's source landing time, the observed
flight's, so the landing share quoted is the judge's). The two-tier readout it is read beside: B22's val readout
(`prior_holdout_b2_20261101/val/free_generation`, 1,000 flights, 2 samples each; its share with the wind: R86).
Tests: `tests/test_baselines.py`, `tests/test_track_judge.py`.

`baseline_profile --artefact <dir> --out <new file>` measures each model at the formal size before a run: the costliest
step (time, peak GPU memory), the mean step of random batches × the epoch's batch count, the select scoring, the host
peak. It trains throw-away models and reads no val.

### R86 · `learning/run_ts.py prior_wind_regrade` — a free-generation readout's landing rate with the flown speed read as a ground speed (2026-11-06)

The user, 2026-11-06: the executor flies without wind, so what it flies is a ground speed; the evaluation's speed gate is
an airspeed window; read the base model's landing rate with the METAR headwind correction, from its STORED val readout
(B22, `prior_holdout_b2_20261101/val/free_generation`), never generated again. `prior_wind_regrade --readout <a
prior_free_generation directory> --out <new dir>` (`--metar-root`, default `data/metar`; `--chunk`; CPU) flies every
stored sentence again from its start with its own words (`campaign/wind_regrade.regrade`, the start of free generation:
`start_moved` with `NO_MOVE`) and refuses one that does not give its stored states (`STATE_BOUND_M`) and its stored
outcome, timeout and go-arounds; then the judge reads it again with a `judge.CrossingWind` (the airport's METAR table,
the UTC of the first predicted step: the flight's entry plus its 2 s row `first_row + start · Δ/2 s`), so the evaluation
judges each approach crossing's speed plus the headwind at the crossing's UTC (evaluation EV23). A flight ends at its
crossing whatever the verdict, so only landed ↔ landing_failed may turn; another change is refused. A val readout is
read only when the prior's written val claim names it (D85), as the Training export reads it; the readout is not
changed. Writes `config.json`, `rows.jsonl` (per sentence: the outcome both ways and, at an approach crossing, the
speed, window, violations both ways, criterion, airspeed estimate and wind block) and `summary.json`
(`wind_regrade.tally`: per side of the prior's selection, airport and stratum, with "all": the landed share both ways,
the turns each way, the wind reports used and the headwind spread). Tests: `tests/test_wind_regrade.py`,
`test_autopilot.py::test_a_crossing_wind_reads_the_flown_speed_as_a_ground_speed_at_the_crossings_utc`.

### R87 · `learning/run_ts.py campaign_train` / `campaign_ceiling` / `campaign_validation` — one runner each for stages C and D (2026-11-06)

The user, 2026-11-06 (readability item 5): the runner pairs of stages C and D merged — the two stages differ in the
aircraft they command, not in their campaign — and the options of designs replaced later deleted:

- `campaign_train --stage C|D` (was `post_train`, R65, and `multi_train`, R84): the command line both stages share is
  `campaign/arguments.py` (`add_shared_arguments`; stage C's own `add_stage_c_arguments`, stage D's own
  `multi_round.add_arguments`). Stage D reads its selection readout by the rule (D249), so a campaign of stage D needs
  speaking workers (`--speak-workers` above 1, or a rule that gives the CPU batches) and `--profile`, each refused by
  name without the other.
- The edge reference a campaign checks is its census's `conformance/edges_v2.npz` (`post-edges-reference-v2`,
  2026-11-23: the steps' aircraft with their kinds, departure runways and lift-off times, each one's "established" and
  the releases, and the windows' judge contract). `post_windows` takes `--recorded-traffic`,
  `--recorded-traffic-artefact` and `--judge-contract` as a campaign does (`arguments.add_recorded_traffic_arguments`),
  so a census of the departures' windows writes a reference that checks the departures' tokens too; its `census.json`
  records the setting (`recorded_traffic`).
- `campaign_ceiling` (was `post_ceiling`, R64, and `multi_ceiling`, R77) and `campaign_validation` (was
  `post_validation` and `multi_validation`): the stage is the campaign's, by its format (`campaign.json`'s schema); a
  stage D validation takes `--speak-workers` and `--profile`, and `--cpu-profile` where the campaign's rule gives the
  CPU batches. The files' formats and the val claims' readers are unchanged.
- Stage D's workers are sized by the program (the user, 2026-11-07, "能放下就开" with the peak rule): `--speak-workers`
  stays the user's (the GPU's count goes with the device rule); the CPU workers (`--cpu-workers` deleted from stage D's
  runners) are as many as the host left by the GPU workers at their peak holds in equal shares at the CPU profile's
  host peak with its margin and what a worker holds beside its batch (so a batch of the profile's size is not drawn
  again at fewer at once), and no more than the cores leave beside the campaign's process and the GPU workers
  (`multi_process._cpu_workers`; the count is in the log's `profiled_fit` line and the validation's `config.json`). At
  D270's last launch memory (host 27.1 GB, GPU 7.8 GB) with its profiles and 5 GPU workers: 10 CPU workers, each share
  1.57 GiB (D270 ran 9). `--draws-together` and `--copy-rows` are deleted from the campaign and the validation: they are
  the profile's (`multi_process.profiled_process`; a profile without one measured the default), and the two profiles of
  a campaign must agree (`require_profiles`). `multi_profile`, `multi_speed` and `window_behaviour` keep them (they set
  what is measured). Stage C keeps `--cpu-workers` (it has no profile).
- Stage D's readers read by the rule (the user, 2026-11-07: "这个也修了"): `campaign_ceiling` of a stage D campaign and
  `multi_compare --read-start` (R69) open their workers as the campaign and the validation do
  (`multi_process.profiled_speakers`: `--speak-workers`, `--profile`, and `--cpu-profile` where the rule gives the CPU
  batches; the fit in their `config.json` / `start_read.json` as `profiled_fit`); the four runners refuse the workers by
  one rule (`multi_process.workers_refused`). Before, both read on the speak device alone and refused a campaign of
  the rule (every campaign since D249). A stage C ceiling refuses `--profile`.
- Deleted options (each a design replaced later; the field stays in the settings, as every record holds it, and takes
  only the value kept: `round_settings.C_KEPT`, `multi_settings.D_KEPT`; another value, and a record without the field,
  is refused by name; a stage D profile is read for the settings it measures, `PROFILED_SETTINGS`, so a profile written
  before (every one records the readout on the speak device) still sizes the workers, and `campaign_validation` checks
  its profiles before the val read's claim): `--method` (only `grpo`), `--group-weight` (only `spread`), stage D's `--window-rule` (only
  D232's windows, `d232`; D146's span windows archived), `--credit` (only `conflict`), `--readout-devices` (only `rule`),
  `--batch-squares` (no bound), `--c-min` (stage C's 0.8) and stage D's `--late-weight` (only 0; D280 replaced by D301,
  deleted by the user 2026-11-24; a record without the field reads as 0, as before).
- Defaults for settings that every campaign has held (the user, 2026-11-06; the field stays required, so a record
  always holds the value): `--weight-decay 0.01`, `--data-sentences 64`, `--select-per-airport` (stage C 200, stage
  D 100), `--front-attention` (stage C `copied`, stage D `merged`), stage C's `--batch-windows 64`,
  `--traffic-hidden 64`, `--traffic-heads 4`, `--select-seed 1337`, stage D's `--spans-s 300 600 1200`,
  `--batch-rows 64 32 24`, and (2026-11-07) stage D's `--select-seed 2035` (D219: every stage D campaign reads the
  same select windows), `--joint-heads 4` (D264) and `--data-weight 0` (D253; the data loss is still recorded). The kinds' counts are `--windows-real`, `--windows-a`, `--windows-d`, `--windows-b` (each
  required) and `--windows-compressed` (default 0).
- Archived: `post_diagnose` (R66), `multi_diagnose` (R75),
  `multi_device_read` (R79), `campaign/diagnose.py` (its seal is `io_utils.seal`; `window_list` mirrors its format to
  read the readouts on disk) and `post/landings.py` (read only by the diagnoses). The user: an experiment script stays
  simple; a reuse does not justify a runner of many options.
- The profiles stay two runners: `post_profile` times stage C's parts (cProfile), `multi_profile` sizes stage D's
  workers (their memory); they share no job.
- **The newest round's rollouts are kept** (the user, 2026-11-23: "以后默认保留最新一轮的rollout数据（可以在新一轮开始的时候
  清空）"; branch `keep-rollouts`): each batch of either stage writes `round_<r>/rollouts_<k>.pt` beside its groups —
  one dict per commanded aircraft per run flown, the added runs too: `place` (its window in the batch's
  `record_<k>.json`), `run`, `member`, `key`, `flight`, `kind`, `outcome`, `reward`, `go_arounds`, `given`, `loss` (the
  judge's `Loss` as a dict), `loss_step`, `other`, `crossing`, `states` (the 2 s rows from row 0), `words`,
  `word_probability`; read with `torch.load(path, weights_only=False)`. The groups are still deleted at the round's end;
  the rollouts of round r − 1 when round r starts. About 0.5 GB a stage C round of 4,000 windows × 8 runs
  (`campaign/round_speak.py`, module docstring). A campaign launched before has none. Since 2026-11-24 (the user) each also holds `reversals` (heading + angle
  reversals drawn), `waste_s` (spacing waste, None where it did not land) and `shortfall` (None without a margin).
- **The tied terms' record** (the user, 2026-11-24): each batch record of either stage holds `tied_terms`
  (`post.branches.tied_record`: per term `reversals` / `waste` / `shortfall` and kind of group `differ` /
  `tied_above_0` / `lost_every_run` / `tied_other`, the groups, sentences, sum and deviation; flat keys, summed in the
  round's `speaking`), at every weight; `round.json` holds `shortfall_readout`, the select readout's margin shortfalls by
  airport and outcome (empty without `--shortfall-margin`), apart from `selection_readout` (design `training.md` §5).

Tests: `tests/test_campaign_train.py`, `tests/test_campaign_train_stage_d.py`, `tests/test_campaign_ceiling.py`,
`tests/test_campaign_ceiling_stage_d.py`, `tests/test_campaign_validation.py`,
`tests/test_campaign_validation_stage_d.py`.

    python learning/run_ts.py campaign_train --stage C --prior <base> --instructions <artefact> --executor <spec> \
        --windows <census> --out 4dTrajectory/outputs/POOLED/post/<campaign id> --rounds 48 --windows-real 400 \
        --windows-a 400 --windows-d 400 --windows-b 400 --seed … --prior-lr … --traffic-lr … --update-groups …
    python learning/run_ts.py campaign_train --stage D … --start-campaign <a campaign> --start-round <r> \
        --speak-workers 5 --profile <gpu profile> --cpu-profile <cpu profile> \
        --out 4dTrajectory/outputs/POOLED/multi/<campaign id>
    python learning/run_ts.py campaign_ceiling --campaign <a campaign of stage C or D> --models start 6 --draws 32 --out <new> \
        [stage D: --speak-workers 5 --profile <gpu profile> --cpu-profile <cpu profile>]
    python learning/run_ts.py campaign_validation --campaign <a campaign> --round <r> --out <new> [stage D: the workers' options]

### R88 · `learning/run_ts.py track_end_readout` — arc ADE, arc FDE and the end against the landing gate of a written readout (2026-11-07)

The user, 2026-11-07: the baselines and the two-tier model are compared on the same arc ADE / arc FDE (the paper
materials' table 1 definition, `docs/paper_materials/metrics_definitions.md` §3), and on where each flown track ENDS
against the landing gate, its three components output too. `track_end_readout --readout <dir> --out <new dir>` reads a
stage B free-generation readout (`ts-prior-free-generation-v5`: each sentence's states from the first predicted step;
a val readout only when the prior's written val claim names it, D85) or a baseline rollout readout
(`baseline_records.READOUT_SCHEMA`: each recorded flight's predicted states, put in the airport frame by the airport's
chart); nothing is flown or judged again. The observed track is the artefact's signals from the start row to the end of
the arrival slice; a flown start more than 1 m from its observed row is refused. Per track (`campaign/track_end.py`):

- `arc_ade_m` (`geometric_metrics.arc_aligned_ade_m`, 64 fractions of each path's own horizontal arc length) and
  `arc_fde_m` (the two last points);
- the END: the last row, or the point on the threshold plane of the RUNWAY IN FORCE at the end where the last step
  crosses it (`on_threshold_plane`). The user, 2026-11-07: the gate of the runway the track actually lands on (v2; v1
  read the observed landed runway's). The runway in force: a free-generation sentence's last runway word that names a
  candidate (`track_end.runway_in_force`; the prior chooses its runway), a baseline's observed landed runway (the
  judge's R on every row); an approach crossing (landed, landing_failed) of another runway is refused
  (`track_end.gate_runway`), a crossed_other_runway is read against the runway in force;
  `before_threshold_m` (along the course; negative past the plane),
  `right_of_course_m`, `above_gate_centre_m` (above LTP + TCH, the evaluation's target); `gate_distance_m`: the 3D
  distance to the evaluation's landing gate on the plane (the runway's half-width laterally, ±22 m about LTP + TCH),
  0 inside it. A runway end with no vertical gate is refused. Every landed track reads exactly 0 (B22's val readout:
  1,927 landings; MAIFormer's: 6);
- `runway` (the gate's), `observed_runway`, `crossed_runway` (the runway of a crossing outcome). B22: 526 of its 1,927
  val landings (505 inside the selection) are on another runway than the observed one, mostly a parallel;
- `h2min_*` (v3; the user, 2026-11-07: the papers' own fixed-horizon measure, for a comparison with their numbers):
  time-aligned over the first 60 2 s rows (120 s) after the start, `h2min_mae_{east,north,height}_m`, `h2min_ade_m`
  (mean 3D distance), `h2min_fde_m` (at 120 s) (`track_end.horizon_errors`); None for a track or an observed track
  shorter than 120 s, counted in the summary's `h2min.tracks`;
- v4 (2026-11-08, C40): every distance on the ground — both tracks on the plane tangent to the WGS84 ellipsoid at the
  gate runway's threshold (`track_end.at_threshold`), the gate's components along the course's true direction; v1–v3
  read the airport frame's chart metres (0.1–0.4 % off, a direction up to 0.13°);
- v5 (2026-11-08, C40, the plan's §10): no common plane — arc ADE / arc FDE and `h2min_*` from both tracks' geodetic
  positions (3D distances between earth-centred positions, the arc on the ellipsoid, east / north in the local frame at
  the observed point); only the gate's components stay on the threshold's tangent plane.

Writes `config.json`, `rows.jsonl` and `summary.json` (per side of the prior's selection and "all"; per airport and
stratum with "all", and per outcome: tracks, landed share, landings on another runway, mean / median / p5 / p95 of each
metric, the gate distance also over the tracks that did not land). Tests: `tests/test_track_end.py`.

    python learning/run_ts.py track_end_readout --readout 4dTrajectory/outputs/POOLED/baselines/patchtst_rel_v24_20261107/val_rollout \
        --out 4dTrajectory/outputs/POOLED/baselines/track_end_20261107/patchtst

### R89 · the test read: a test artefact, the base's free generation and the baselines on the test days (2026-11-07)

The user, 2026-11-07: the comparison of the base and the baselines is read on the test days, the base without wind
(its instructions and executor have none). No new runner: the instruction runners build the TEST artefact (C32), and
the readers take `--split test` of it, each model once (`labeller.test_reads`). In order, from a commit:

    S=4dTrajectory/outputs/POOLED/instruction_language/v24_20261101; T=${S}_test
    python learning/run_ts.py instruction_signals --open-test $S --out $T
    python learning/run_ts.py instruction_spec --dir $T --spec-from $S
    python learning/run_ts.py instruction_labels --dir $T
    python learning/run_ts.py instruction_closed_loop --row-interval-s 4 --instructions $T --executor 4dTrajectory/outputs/POOLED/executor/v31_20261101 \
        --no-overshoot-flip --start-rate commanded         # v24's correction rule: refused unless the source's
    python learning/run_ts.py prior_free_generation --prior <base run> --instructions $T --executor <the same> --split test \
        --per-airport 200 --samples 2 --seed 1337 --chunk 400 --device cuda --out <new>
    python learning/run_ts.py baseline_evaluate --checkpoint <baseline run>/checkpoint.pt --like <that readout> --out <new>
    python learning/run_ts.py track_end_readout --readout <each readout> --out <new>

`--open-test` refuses another harvest (each airport's eligible set), build configuration or candidates than the
source's, and `--limit` (no smoke of the test days); the closed loop refuses another correction rule, executor parameters
or row interval than the source's (`instruction_closed_loop.reading_differs`). The ledger of every test artefact of a
source is ``<source>.test_reads/``.

Tests: `test_instruction_vocabulary.py` (`test_a_test_artefact_holds_the_test_days_alone_and_keeps_its_sources_files`),
`test_instruction_signals_split.py` (`--open-test`'s refusals), `test_test_reads.py`, `test_prior_free_generation.py`
(`--split test`), `test_baselines.py` (the test split's tracks, claim and source), `test_autopilot.py` /
`test_closed_loop.py` (the checks read the source's references), `test_instruction_labeller.py` (the test readout).

### R90 · `learning/run_ts.py optimizer_evaluate` — the trajectory optimizer from the two-tier start, judged as the base is (2026-11-08)

The user, 2026-11-08: the paper table's "Optimization" row, the optimizer on the single-aircraft test flights, CPU only,
beside a running campaign. `optimizer_evaluate --recipe <recipe.json> --like <prior_free_generation dir> --out <new dir>
--processes N` takes the readout's flights, starts and time limits as `baseline_evaluate` does (R85), and flies each with
one constrained solve (`scenario_solve.optimize_scenario_shortest_iaf`: the landed runway's procedure, the shortest
feasible IAF path, the Solve view's single-aircraft optimizer) from the closed-loop sentence's state at the first
predicted step (the observed position, the start rule's track, ground speed and vertical rate; the scenario's mass,
airframe and threshold target). The replay on the executor's plant goes onto the 2 s rows (interpolated; its last sample
carried straight on to the next row, under 2 s), cut at the time limit, and is judged by `judge.outcome_of_track` (R the
landed runway, G false) with no wind (the optimizer flies its plant in still air, as the executor does); separation from
the recorded traffic as stage C's. Outcomes the judge does not give: `no_dynamics` (no flight model), `no_solution` (no
IAF solved), `replay_ended` (the replay stops before the threshold plane and before the limit); none is landed. The
recipe (`docs/paper_materials/results/optimizer/recipe_solve_defaults.json`: the optimizer's defaults) is the "model" of
the test ledger (`labeller.test_reads`); no smoke of val or test. Writes `baseline_evaluate`'s format under
`ts-optimizer-rollout-v1` (`baseline_records.OPTIMIZER_READOUT_SCHEMA`), which `track_end_readout` (R88) reads like a
baseline's; a flight without a solution has no record, so R88's tables count only the flown ones (its `not_recorded`).
Run it with `OMP_NUM_THREADS=1` (one solver thread a process) under `nice -n 19`.

Tests: `test_optimizer_evaluate.py` (the start state, the replay on the 2 s rows).

### R91 · `learning/run_ts.py fixed_windows` — a fixed multi-aircraft window set (2026-11-09; named `test_windows` until 2026-11-16)

The user, 2026-11-16: the drawer takes the artefact and split to draw from and writes the lists; the val days by default
(`--split` another split of a development artefact), the test days only with `--test` (a TEST artefact; a test artefact
without `--test` and a development artefact with it are refused). Every reader of a list (`campaign_test`, R100;
`./py -m evaluation.windows`; `traffic_optimization.py read`) reads a list of the val days without a claim and a list of
the test days only with `--test` (`traffic_windows.record.checked_list`), claimed once in the ledger. What follows was
written for the test set and holds for any split.

The user, 2026-11-09: the windows of the test days, a real list and an augmented list, fixed as the test set
(multi-aircraft control D295); 2026-11-13: one test set for every method, built by the shared window layer
(`traffic_windows.fixed_sets`, architecture plan step 4.4). `fixed_windows --test --instructions <TEST artefact> --interval-s 4
--out <new dir>` opens no model and no executor: it reads the test split's scene and
the flights that may be commanded (`traffic_windows.scene.commandable_windows`), and which of them hold a closed-loop
sentence at Δ (only the index of the closed-loop file). It draws `real.json` (100 windows of each airport and span, the
readouts' rule) and `augmented.json` (20 of each airport, span and kind A, D, B, compressed, compressed further, built
from the real list's windows). A window left out is passed over and the next in the drawn order tried, so every group
holds its full count; a group with fewer is refused by name, never written short (the user, 2026-11-15: "不要抽出来才剔除不能跑的
确保抽够"). A window is kept only when both methods can fly every commanded aircraft of it: the
two-tier model a flight with a closed-loop sentence, the optimizer every flight that may be commanded; the header counts
the flights each method cannot fly (``unflyable``) and the windows left out by reason (``left_out``, ``drawn``). Format
`traffic-fixed-windows-v1` (`traffic_windows.record.FIXED_WINDOWS_SCHEMA`: `WindowRecord`s with the build's inputs,
commit and counts; the set of 2026-11-09, `ts-fixed-windows-v1`, is a record and refused by name). It reads every
window back and rebuilds it from its record (`fixed_sets.rebuilt`, refused by name when it differs), writes `SHA256SUMS`
and makes the files read-only. Under `outputs/` only from a clean tree. CPU, no GPU; `OMP_NUM_THREADS=1 nice -n 19`
beside a campaign. Options: `--spans-min`, `--seed` (20261109), `--per-airport`, `--augmented-per-airport`,
`--procedure-root`; `--augmented-per-airport 0` writes the real list alone (the user, 2026-11-15, for KAUS). Tests:
`test_fixed_sets.py`.

### R92 · the KAUS chain: a held-out test artefact, its closed loop and its fixed windows (2026-11-09)

The user, 2026-11-09: KAUS's data chain through, all of KAUS as test, with multi-aircraft windows (outline D296). No new
runner; the test artefact's chain (R89) with `--held-out`, then the fixed windows (R91). In order, from a commit:

    S=4dTrajectory/outputs/POOLED/instruction_language/v24_20261101; K=${S}_kaus
    python learning/run_ts.py instruction_signals --open-test $S --held-out KAUS --out $K
    python learning/run_ts.py instruction_spec --dir $K --spec-from $S
    python learning/run_ts.py instruction_labels --dir $K
    python learning/run_ts.py instruction_closed_loop --row-interval-s 4 --instructions $K --executor 4dTrajectory/outputs/POOLED/executor/v31_20261101 \
        --no-overshoot-flip --start-rate commanded
    python learning/run_ts.py fixed_windows --test --instructions $K --executor 4dTrajectory/outputs/POOLED/executor/v31_20261101 --interval-s 4 \
        --out 4dTrajectory/outputs/POOLED/multi/test_windows_kaus_v24_<date>

`--held-out` refuses a harvest whose days are not the deal's, `--airports`, and use without `--open-test`. No model is
read; a model's KAUS read later claims in ``v24_20261101.KAUS.test_reads/``. CPU only; beside a campaign with few
workers at `nice -n 19`. Tests: `test_instruction_vocabulary.py`
(`test_a_held_out_airports_test_artefact_holds_every_day_of_its_deal_and_keeps_its_sources_spec`),
`test_instruction_signals_split.py` (the refusals), `data_pipe/scenes/tests/test_held_out_split.py`.


### R94 · `run_ts.py kv_cache` — what the speaker's cache changes: words, outcomes, time (2026-11-12)

The user, 2026-11-12: measure whether the cache of the time attention changes the accuracy and the time of speaking, on
the CPU, and the runner runs on the GPU too (the user, later the same day); the stage D model a parameter; the
closed-loop comparison always (prior D304). One model speaks select inputs
twice in the same loops with the same random numbers: with the cache (every speaker's) and without it (`Speaker(…,
cache=False)`: the model on every row again at each row). Stage B: `kv_cache --prior <run> --instructions <artefact>
--executor <spec> --per-airport N` (flights drawn by `free_generation.draw`, numbers of sample 0, `SpeakingLoop`);
stage D: `kv_cache --campaign <multi campaign> --round start|<k> --per-airport N` (windows drawn from the campaign's
selection readout, the readout's numbers, the readout's window loop). `--batch` (flights or commanded aircraft a loop,
default 1), `--device` (the model's, default `cpu`; on `cuda` each tick's clock waits for the device; the executor
stays on the CPU), `--threads` (torch's, default 1), `--seed` (1337), `--out` (new), `--smoke` (a tree with changes). Writes
`kv_cache.json` (`ts-kv-cache-v1`: the rows with the same words and outcome, the first step where the words differ,
the largest difference of a word's log-probability before it, the share landed of each run; each run's tick times, by
rows held in bins of 32, and its whole time, the ratio uncached / cached), `rows.jsonl`, `ticks.npz`. A warm-up of
20 ticks in each run is thrown away; the two runs of a loop follow each other, their order alternating. No criterion is
applied. Tests: `test_kv_cache.py`; the uncached speaker's behaviour in `test_prior_speaker.py`, `test_multi_joint.py`,
`test_post_traffic_attention.py`, `test_prior_model.py`.

### R95 · `run_ts.py campaign_training_export` — the Training sets of stages C and D: a campaign's windows flown by its rounds (2026-11-12)

The user, 2026-11-12: one export for both stages, no second copy of similar code ("如果要实现导出工具 尽量实现一个通用的 不要
重复写相似代码"). Replaces `post_training_export` (stage C) and stage D's version 1 export (archived). The stage comes from the
campaign's format: `campaign/window_training_export.py` holds the export (the arguments, the windows of each airport,
each round's model flying them, the flights' heads, the set and its index entry; `StageExport` the parts of a stage),
`STAGE_C` there (one commanded aircraft, windows of `--kinds`, D113) and `campaign/multi_training_export.py` `STAGE_D`
(every arrival of the window commanded: the selection readout's real aligned windows, D232, drawn per airport with
`--seed`; the readout's loop, numbers and batches by span; the losses no commanded aircraft answered written too,
answered by none and costing nothing, D145). Writes `training/index_post_v5.json` (stage C) or
`training/index_multi_v3.json` (stage D), sample `aeroviz-training-window-sample-v9` (v8 before 2026-11-14), and the airport's procedure file
`training/procedure_v1.json` (R96).

    python learning/run_ts.py campaign_training_export --campaign 4dTrajectory/outputs/POOLED/post/<id> --rounds start 45 \
        --split select --per-airport 10 --kinds real A D B --set-id <id> --name "<name>"
    python learning/run_ts.py campaign_training_export --campaign 4dTrajectory/outputs/POOLED/multi/<id> --rounds 15 \
        --split select --per-airport 10 --set-id <id> --name "<name>"

`--windows <list.json>` exports a window list's windows (D176); `--kinds` is refused for stage D. Each commanded flight's
closed-loop sentence is flown again with today's executor (D305): within 0.25 m of its stored states and to its stored
outcome it is written with the states flown again; otherwise every window holding it is left out before a round flies,
and the flight is named in the cohort (`changedByExecutor`); the windows kept keep the numbers of their place in the
draw. The KRDU smoke of D303 r15 (2026-11-12): the one drawn window held a flight 0.30 m apart, left out. Tests:
`test_window_training_export.py`, `test_multi_training_export.py`.

- **The mask option** (`--masks <contract>`; the user, 2026-11-14 / 11-21): the set's models speak under the contract
  named in place of the campaign's; the set's model names it (``procedureMasks``), its ``settings`` still the
  campaign's (``mask_contract``); the Learning view names a set spoken under another contract by it. A set written
  before the contracts holds the groups (``masks``) and is named by them.
- **A set's model says how its models trained** (2026-11-14, the Learning view's comparison, frontend AV64):
  ``settings`` as the campaign READS them (`asdict` of its stage's settings class: a setting added after the record has
  its default), ``loss`` (``clip`` = `post.loss.CLIP`; ``kl_weight`` = `StageExport.kl_weight`: stage C's round passes
  none, so `KL_WEIGHT`; stage D's setting), ``startCampaign`` (null, or the start campaign's directory, stage, settings,
  loss) and ``base`` (the base model's prior, checkpoint sha256 and `trained_settings`) — `model_training`. The title
  names no stage.

### R96 · `run_ts.py training_procedure` — each airport's procedure file of the Training view, beside the published sets (2026-11-14)

The user, 2026-11-14: the procedure's limits are the runways', not a set's ("整块搬"). The exports of stages B, C and D
write `training/procedure_v1.json` (`aeroviz-training-procedure-v1`, `campaign/training_procedure.py`) beside the sets
they write; the sets published before it (prior sample v6, window sample v8) have none, and the view opens no set of
stages B, C or D without it. The runner writes it for each airport of an instruction artefact (its candidates; the
finals from the CIFP documents under `--procedure-root`, as the exports compute them): written where none, left where
the same text, refused where another; every airport (each must have a `training/` directory) checked before any is
written.

    python learning/run_ts.py training_procedure --instructions outputs/learning/POOLED/instruction_language/<id> \
        [--root <airports root>] [--airports KRDU ...]

Test: `test_training_procedure.py`.

### R97 · `run_ts.py generation_records` — a free-generation readout's sentences as evaluation records, for the Evaluate view (2026-11-14)

The user, 2026-11-14: the Evaluate view shows the test days ("evaluation 里当然要看测试数据"); publish the base model's
test-day tracks, from the newest code. The v4 successor of R35 + R38 (archived with instruction-v3): it reads a
`ts-prior-free-generation-v6` readout of any split (val only under the prior's written claim of its val read, D85; a
test readout is written once by its test read), starts each sample's sentences of an airport as the readout started them
(`autopilot.start.Start`, from the first predicted step) and tells them their own words (`prior_training_sets.step_words`);
each must fly its stored states again within `STATE_BOUND_M` (1e-6 m) to its stored outcome, timeout and go-arounds, or
nothing is written. Per sample and airport (``records/sample_<k>/<ICAO>``): the control-path records
(`campaign.executor_records`, `executor_track` moved there from `executor_replay`), their summary and evaluation report.
A recorded sentence that crossed another runway than the observed flight's (landed or landing_failed) is graded again
on the runway it crossed (``landed_runway/sample_<k>/<ICAO>``: ``source.runway`` that runway, the target its threshold,
`landing_judge.threshold_target` — the landing judge's own target); the comparison builder draws a pass there as
``otherRunway``. Only the sentences of the flights inside the base model's selection are flown again and recorded
(`prior.selection.side` on the readout's `selection`, the stored sentence's withheld outcome and the faulty flights,
`labeller.faults.faulty_flights`): the readout's readings and the thesis count those flights; the others are counted by
side (``left_out``) (the user, 2026-11-15, v3; v2 recorded every flight). ``records.json`` (`ts-generation-records-v3`):
one row per sentence inside and per sample × airport the counts, the flights left out by side, the pass rate on the
observed and on the landed runway (over every sentence inside) and ADE / FDE. The publisher's
``--generation-records`` mode publishes it (`GENERATION_PUBLICATION_SCHEMA` v3, any split the viewer names).

    python learning/run_ts.py generation_records --readout <a prior_free_generation directory> --out <a new directory> \
        [--airports KRDU ...] [--device cpu]

Smoke on the base's test readout at KSJC (2026-11-14, 400 sentences, 50 s on one CPU thread): every landed sentence
passes on the runway it crossed, every other outcome fails — the readout's own landing verdicts. Test:
`test_generation_records.py`, `test_publish_ts_experiment_trajectories.py`.

### R98 · `run_ts.py rollout_records` — a rolled readout's records graded airport by airport, for the Evaluate view (2026-11-14)

The user, 2026-11-14: publish the test-day tracks of the three relative-frame position-only baselines (PatchTST,
iTransformer, MAIFormer; `baseline_evaluate`, R85) and of the trajectory optimizer (`optimizer_evaluate`, R90) to the
Evaluate view beside the base model's (R97). Such a readout writes one record directory for all its airports; the viewer
reads one category an airport. Nothing is flown, rolled or solved again and no model is read: per airport
(``records/<ICAO>``) the readout's records are linked (eval, states and reference files), its summary is cut to them
(`executor_records.summary_of`: the counts and the accuracy block rebuilt from their own rows — the same block
`write_batch` writes for those rows) and today's evaluation package grades them as the readout did (`grading_options`:
a baseline with the METAR wind of its own METAR root, the optimizer without). Only the flights the readout puts inside
the base model's selection (its rows' ``side``) are linked and graded; the others are counted by side (``left_out``)
(the user, 2026-11-15, v2; v1 held every flight). ``records.json`` (`ts-rollout-records-v2`): the readout (its
directory, schema, model, split, checkpoint or recipe, the readout whose flights and starts it took), the evaluation's
options, and per airport the readout's flights inside the selection (``rows.jsonl``, those not recorded too), the
flights left out by side, the recorded, the outcomes, today's verdicts, the pass rate (pass over every flight inside:
one not recorded does not pass), ADE / FDE over the recorded. The publisher's ``--rollout-records`` mode publishes it (`ROLLOUT_PUBLICATION_SCHEMA` v1); the records'
``position`` / ``rollout`` and ``optimizer`` / ``to-threshold`` are listed in `published_records` and the frontend.

    python learning/run_ts.py rollout_records --readout <a baseline_evaluate or optimizer_evaluate directory> --out <a new directory>

Smoke on the test readouts (2026-11-14, ~5 s each): today's verdicts equal the readouts' own reports — the optimizer
418 pass / 485 fail of 903 recorded, MAIFormer 3 / 997 of 1000. Tests: `test_rollout_records.py`,
`test_executor_records.py` (the cut summary), `test_publish_ts_experiment_trajectories.py`.

### R99 · `run_ts.py campaign_status` — a post-training campaign at a glance (stage C or D), one command for every campaign (2026-11-15)

The user, 2026-11-15: "能不能搞一个通用的status脚本？现在每次要重复写一个" — each campaign's run directory held its own
hand-written `status.sh`. Since 2026-11-24 it reads stage C's campaigns too, the same way (the user: "应该是统一的 这两个
阶段在各种意义上 都不应该有根本区别"): the one place the records differ is an airport's whole cell in the select readout
(stage D splits it by window length and kind, its whole ``all`` / ``all``; stage C's is the airport's cell itself),
read in one function (`whole_cell`). Everything is read from the campaign's own records; nothing is written. The head: the
campaign, its start (campaign and round, or the base for a stage C campaign started from it: then no start's rounds,
and its first round is counted alone), the settings in which it differs from its start's campaign (the two records'
``inputs.settings`` as written; a field one record does not hold reads "not recorded"), the commit it started at, and
what runs on it now (a ``campaign_train`` process writing it or a ``campaign_ceiling`` process reading it, found by
command line and working directory, with the number of processes), with the free disk. The rounds newest first, a line
each from ``round.json``: landed % / lost separation % of the select readout over every airport (ONE draw), KL, heading
reversals a minute, aircraft failed in the speaking, margin-shortfall groups, speed-mask rows, ``--airport`` (KRDU) apart
from the others, the end; a column an older record does not hold reads ``n/a`` (with the head's "not recorded", a
compatibility the user granted on 2026-11-15 for this display only); a round begun shows its phase and its
batches spoken against the last finished round's. Then the start's campaign's ``--start-rounds`` (6) rounds up to the
start round, and every 8-draw read (``ceiling_*`` beside the campaign whose ``config.json`` names it): each model's
landed % / lost % over its draws. Import-light (no torch, no C++): the two stages' formats are mirrors
(`POST_CAMPAIGN_SCHEMA`, `MULTI_CAMPAIGN_SCHEMA`, checked by the test); a campaign of another format, or with no
``campaign.json``, is refused by name. A column stage C's round records never hold (``failed``: the aircraft failed in
the speaking, a stage D count) reads ``n/a`` there. `tests/test_campaign_status.py`.

    ./py learning/run_ts.py campaign_status --campaign <campaign id or directory> [--airport KRDU] [--start-rounds 6]

A campaign id alone (no ``/``) is looked up in ``outputs/learning/POOLED/post`` and ``…/multi`` (found in both or in
neither: refused). `scripts/campaign_status.sh` matches its words against both stages' campaigns.

### R100 · `run_ts.py campaign_test` — a stage D round read once on a fixed multi-aircraft test list; the KAUS test (2026-11-15)

The user, 2026-11-15: our model on the same fixed test windows the optimizer and MAIFormer read, and KAUS (the held-out
airport) too: "不要自己再开发一套 数据抽取窗口构建的程序 都用现有的模块 你的脚本只是组织实验". The list (`real` or
`augmented`) of a fixed set (R91) is read after the set's `SHA256SUMS` (`traffic_windows.record.checked_list`; a list of the
val days is of the campaign's artefact and read without a claim, a list of the test days only with `--test`, 2026-11-16); its
test artefact must be opened from the campaign's artefact (`labeller.artefact.opened_from`) and its Δ the prior's. Each
window is rebuilt by the window layer from its record (`fixed_sets.rebuilt`, on the opened test split) and flown as
stage D's selection readout flies a window (`multi_readout.selection_readout`, draw 0's numbers by place, the device
rule of the campaign through speaking workers sized from its profiles, as `campaign_validation`). The commanded aircraft
the two-tier model does not fly (`campaign.flyable.not_flown`: a takeover the start refuses) stay recorded as traffic and
are counted, ``not_flown: <reason>``, and left out of the ``test`` shares, which are of the aircraft flown
(`ts-multi-test-v2`, the user 2026-11-18: an aircraft not taken over is no failure of the model). Once a model and
list: reader ``campaign_test_<list>`` in the test artefact's ledger (`labeller.test_reads`; KAUS:
``v24_20261101.KAUS.test_reads/``), claimed after the checks and before the test split is opened, spent after
``readout.json``; a clean tree and a formal campaign. ``--smoke AIRPORT``: 3 real windows a span and one of each augmented
kind and span of AIRPORT on the select days, drawn by `fixed_sets.real_list` / `augmented_list`, each rebuilt from its
record; any tree, no claim. Writes ``config.json``, ``windows.jsonl`` (a line a window, its place in the set),
``readout.json`` (``readout``: stage D's readout of the flown aircraft; ``test``: by airport, span and kind).

The speaking workers get the list's windows when they are forked (`Speakers(selection=)`) and never draw them again
(2026-11-16; before, they drew the campaign's selection and the read was refused). The mask options
(`--masks <contract>`) reads under another mask contract than the campaign's (the campaign's own is refused); reader
``campaign_test_<list>_<contract>`` (e.g. ``campaign_test_real_approach-v6``), recorded in ``config.json`` as
``mask_contract`` (the user, 2026-11-16 / 11-21; reads before 2026-11-21 were named by the groups, e.g. ``full``).

On a held-out airport's test artefact the prior opens with that airport's own candidates (`prior.checkpoint.open_prior`:
the checkpoint and the procedure masks checked against the artefact's source; the prior reads an airport only through
its candidates, so it flies there as designed; a held-out airport among the source's is refused).

    ./py learning/run_ts.py campaign_test --campaign <campaign> --round <r> --windows <set> --list real --out <new dir> \
        --speak-workers 5 --profile <gpu profile> --cpu-profile <cpu profile>
    learning/ts_transformer/experiments/kaus_test.sh <campaign> <round> <KAUS set dir> <out dir> 5 <gpu profile> [<cpu profile>]

The read is `campaign/multi_list_read` (2026-11-18); the runner only writes its readout. `./py -m
evaluation.windows.two_tier` (same arguments; reader ``two_tier_windows_<list>…``) runs the same read and writes, beside
the same ``windows.jsonl`` and ``readout.json``, the window tracks (`evaluation.windows.tracks`, method ``two_tier``):
each flown aircraft's states on the 2 s rows from its start, the executor states and load factors derived from them as
for a position-only method, and in its ``extra`` its own verdict, words and the runway and go-around in force a Δ row
(the user, 2026-11-18: any multi-aircraft list, real and augmented, by calling the two-tier model's own reading and
judging).

`kaus_test.sh` only orders the two runners: `fixed_windows --test` on the KAUS test artefact (R92) with `--per-airport 500
--augmented-per-airport 0` (1,500 real windows, 500 a span; the user, 2026-11-15) when the set does not exist yet, then
`campaign_test --list real`. Tests: `test_campaign_test.py`, `test_fixed_sets.py`, `test_prior_free_generation.py`.

### R101 · `run_ts.py qualitative_cases` — the thesis's qualitative cases of a stage D round, as Training sets for set_records (2026-11-15)

The user, 2026-11-15: pick the qualitative cases of the newest post-training round (thesis §6.4) — failures (ground
contact, out of time, loss of separation), generation out of distribution, avoiding the observed traffic (records that
lose separation; a detour), interaction in complicated traffic — and publish their tracks to Evaluate's experiments, one
airport a kind where it can be, one window a set for the window kinds. The select split only.

The pool is one stage D round's select windows flown once by its checkpoint, written by `campaign_training_export` (R95)
into a root of its own (allowed by the user: "可以拿 d308 r9 的最新checkpoint 重新生成select的航迹"). The runner reads it
(one round, refused otherwise), builds the campaign's select windows again (`selection_windows`, the pool's draw of all of
them) and requires each pool window's commanded flights; it reads each commanded aircraft's outcome, loss
responsibility (``answering``), go-arounds, given rows, said heading and speed words, arc ADE against its observed path
(both routes, no observed fault), and judges separation twice with the census (`multi.census`): on the records, and one
aircraft on its record against the others as flown (the user's "反事实：observed 会冲突"). The flown positions are rebuilt
from the pool and must give the pool's losses; a window that does not (an aircraft's end, see the module docstring) gives
no case of the second judgement and is counted (``notRebuilt``). An aircraft that answered for a loss is a case of the loss
kind only: it went silent and flew on unsaid, so its outcome after the loss is not the model's.

It writes, under ``--out``: each kind's Training set(s) under ``airports/<ICAO>/training/`` (stage D's index, sample and
procedure file, cut from the pool: only the chosen windows, a set of aircraft only those aircraft), and ``cases.json``
(``ts-qualitative-cases-v1``: the pool, each kind's rule, candidates by airport, shortfalls, cases and every aircraft's
row), and ``recorded_losses.json`` (``ts-qualitative-recorded-losses-v1``, the user 2026-11-16: per set, airport and window
of the set's sample, each commanded aircraft's first loss of separation on the records, census on the records with a
commanded or a recorded aircraft, s on the window's clock, or null). Each set is then flown again by
`aeroviz_backend.autopilot_segment.set_records --stage D --root <out>/airports --recorded-losses <out>/recorded_losses.json`
(records v3: each record's loss on its observed flight, ``recorded_lost_separation.json``) and published with ``--set-records`` (intents first). A kind short of its count is written with what it found and says
so (``short``); no condition is relaxed.

    python learning/run_ts.py qualitative_cases --pool <campaign_training_export root> --pool-set <its set id> \
        --set-prefix <the case sets' id prefix, e.g. qual_d308_r9> \
        --out <a new directory> [--smoke]

A formal run needs a clean tree (``--smoke`` is recorded). ~10 min on the D308 r9 pool (1443 windows, CPU), mostly the
campaign's checks and the windows.

### R102 · `run_ts.py campaign_helper` — a second machine speaks a stage D campaign's batches beside it (2026-11-17)

The user, 2026-11-17 ("用两台机器一起来speak"). The campaign runs with ``campaign_train --shared-speaking``: each batch
is claimed before it is spoken (``claim_<k>`` in the round's directory, created exclusively; `round_speak.claimed`),
and the launch marks that it shares (``helpers/shared``). The helper runs on a machine that sees the campaign's
directory and its inputs through NFS at the checkout's ``outputs`` and ``data`` links, with the same commit and its own
C++ build; it runs the campaign's start checks on that build (`require_conforming_closed_loop`, `checked_edges`),
then each round draws the windows as the campaign does, loads the round's model and speaks with ``--workers`` CPU
workers the batches it claims, from the end of the campaign's order (the campaign's workers take them from the
start). A batch's words depend only on its inputs and its device's kind, and a done batch is kept whatever device drew
it, so the round is the one a single machine speaks; each record holds the commit and device that spoke it. The
campaign waits for the helper's records and speaks itself the batches of a helper whose heartbeat
(``helpers/<holder>.alive``, every 30 s) is older than 10 min (`round_speak.elsewhere_records`). The pass and the
readout run on the campaign's machine only. The helper's workers share its host memory (less 15 %), a batch past its
share spoken again with half the workers, down to one.

    python learning/run_ts.py campaign_helper --campaign outputs/learning/POOLED/multi/<campaign> --workers 8 \
        [--campaign-main <the campaign machine's main checkout>] [--holder <name, default the machine's>] [--draws-together 4]

The campaign records its inputs as absolute paths on its machine; ``--campaign-main`` names its main checkout (e.g.
``<repo>``) and each input is read at the same place under the helper's checkout
(`data_roots.this_checkout`'s ``main``). 工作站 (2026-11-17): the 1.103 ``outputs`` (rw) and ``data`` (ro) mounted at
``/mnt/thesis/``, the helper's checkout's links pointing there.

### R103 · `run_ts.py waste_buffer_read` — the waste and the buffer entries of stage D models on the select windows (2026-11-18)

The user, 2026-11-18: the stage D chain (D270 … D309 r7) gets its spacing waste and buffer entries measured again by
one script on the newest code, on the CPU of a second machine. Each model (the campaign's start or a round's
checkpoint) flies the select windows of the selection readout once, with the numbers of draw 0, in stage D's window
loop with the campaign's settings, every batch on CPU workers (no device rule). The code is this checkout's, not the
campaign's: the read is not the round's selection readout, and ``round_landed`` (from ``round.json``) is written
beside its landed share, with no check. Of each commanded aircraft: its outcome, its waste as training counts it
(`multi.spacing.window_wastes`, the campaign's waste settings; landed only) and its least margin (the smallest margin of
a pair it answers for under 1 + k, k the campaign's ``shortfall_margin``, at the steps at which it drew instructions;
`MarginLoop`, which changes nothing the loop computes). Of each model, in all and by airport: the landed and lost
shares, the mean waste of the landed aircraft and the buffer entries (the share of all its aircraft with a least margin
from 1 to under 1 + k). The workers share the host's memory as `campaign_helper`'s (`multi_process.host_levels`). Clean
tree; the machine's build checked first.

    python learning/run_ts.py waste_buffer_read --campaign outputs/learning/POOLED/multi/<campaign> \
        --models start 0 1 2 --out <a new directory> --workers 10 [--campaign-main <the campaign machine's checkout>]

On 工作站 (2026-11-18), copy the inputs instead of the NFS mount: the instruction artefact (select closed loop, the
train/val signals and sentences that the executor's check reads), the executor spec, the prior, the windows'
conformance, ``data/airports`` without terrain, and of the campaigns the ``campaign.json`` files and every start
checkpoint of the chain back to stage C. 10 workers: about 4.5 min a model (1,500 windows), about 50 s to open.
### R104 · `run_ts.py recorded_traffic` — the recorded-traffic artefact of an instruction artefact (2026-11-20)

Writes C41's artefact into a new directory: every departure and `other` slice of the rosters of the artefact's airports,
dealt to the artefact's splits by the day of its first row. A slice of a sealed test day, of a day another artefact
holds, or outside the deal is counted by reason from the roster's metadata, its track never opened; a slice with fewer
than two rows on the grid is counted out (`fewer_than_two_rows`). `--workers` processes read the tracks (6 on the
32 GB box: 8 ran out of memory on v24).

    python learning/run_ts.py recorded_traffic --artefact outputs/learning/POOLED/instruction_language/v24_20261101 \
        --rosters data/recorded_traffic_kinds_20261120_r2/rosters \
        --out outputs/learning/POOLED/recorded_traffic_20261120_r3/v24_20261101 --workers 6

v24 (2026-11-20, about 4 min, 800 MB; rosters `other` v2, a rostered arrival on its landing day): train 5,116–14,488
departures and 12,197–70,196 `other` slices an airport (KMSY … KSJC), select 736–2,427 / 1,741–12,166, val 1,176–3,651 /
2,311–17,681; the slices of v24's own arrivals left out (`artefact_arrival`, 7,089–21,679 an airport); counts in
`recorded_traffic.json`. v27 (2026-11-22, `outputs/learning/POOLED/recorded_traffic_20261122/v27_20261121`, read-only, `SHA256SUMS`): the same counts as v24 in every airport, kind and split. The earlier builds (`recorded_traffic_20261120/`, `_r2/`, and the v1 rosters) were made by
unfinished code and were superseded and deleted 2026-11-20.

### R105 · `run_ts.py recorded_traffic_census` — losses with the recorded-traffic kinds on the select windows (2026-11-20)

The gate S6 of `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md`: one level a run (`--level`, above arrivals
with `--artefact`, C41's artefact). The campaign's settings at that level draw the select windows of stage D's
selection readout; the judge is unchanged. (a) every pair of a window on the records, by pair kind (arr–arr …
other–other): steps with a loss, losses (a pair at a step), pairs, windows; (b) the model of `--round` flies the windows
as the readout does (draw 0): its readout summed over the airports, and each loss of a commanded aircraft by partner
(commanded, arrival, departure, other) and class (excused: the same pair loses on the records at that step; charged:
every other). Both count the losses a runway rule would allow (a count only): an arrival and a departure, or two
departures, with the departure's runway (the artefact's) and the arrival's runway in force on one strip, either end.
CPU workers as R103; a clean tree; writes `config.json` and `census.json` into `--out` (new).
A stage C campaign (2026-11-22): its selection readout's windows at the level, flown as that readout flies them; (b) is each window's own loss by partner kind and `records_too` / `model_only` (the records lose the same pair at that step); at `arrivals` `readout_is_rounds` compares the readout with the round's own. Run it with `OMP_NUM_THREADS=1` (the campaign's speaking).

    python learning/run_ts.py recorded_traffic_census --campaign outputs/learning/POOLED/multi/multi_d309_least_gap_from_d308_r11_20261115 \
        --round 7 --level departures --artefact outputs/learning/POOLED/recorded_traffic_20261120_r3/v24_20261101 \
        --out outputs/learning/POOLED/multi/recorded_traffic_census_d309_r7_20261120/departures --workers 8

### R106 · `run_ts.py case_export` — the case library's cases as Training sets of stage C, one window each (2026-11-22)

The user, 2026-11-22: "建一个案例库 导出 后面可追加案例"; "training 最好是增量导出". The library
`docs/learning/ts_transformer/two_tier/cases/cases.json` (`ts-case-library-v1`, its README beside it) lists each case: a
stage C campaign, the model (`start` or a round), the masks (null: the campaign's), the numbers (`train`: run d of window
p of round r's training draw, `branches.landed_numbers`; `select`: draw d of the readout's window p,
`round_readout.readout_numbers`) and the window's identity, checked at that place. Each case named (default every case)
whose set `case_<id>` its airport's `index_post_v5.json` does not list is flown again under today's code, the window
alone, and written with the cohort form `case` (the frontend's `TrainingWindowCase`); a listed case is skipped. Earlier
cases of another export are listed under `elsewhere`, never flown. A clean tree unless `--smoke`.

Since 2026-11-27 (the user: an export of one window must not open the whole training set, "为什么不只取机场context和所在
窗口？") a training case's window is built from its round's record (`round.json`'s ``windows`` at its place,
`round_loop.window_of_record`) on the real window of its flight, in a context of that window's flights alone
(`open_context`'s ``held``, `traffic_windows.scene.held_for`): its airport's geometry and finals, the flights and
recorded tracks in the air from 10 min before its flight's first row to 1 h after its last, and the flight its record
moves; the held scene refuses by name a question outside that span (so a case flies as in the whole scene, or is
refused), a compressed window and window A's draw on it. The signals, closed-loop sentences and recorded tracks of
those flights alone are read, streamed out of the split's `.npz` arrays (`labeller.artefact.npz_rows`); the index files
(``signals.json``, ``labels.json``, ``recorded_traffic.json``, the harvest manifests) are still read whole. One
context a training case; a selection case's window is still drawn among the readout's windows, in a context of every
airport (the selection cases of one campaign and contract share one). The five D325 KRDU cases: peak 1.74 GB, 1 min
34 s, their sets the same as the airport-wide export's but for the commit (that export: peak about 3.8 GB, before it
over 4 GB for the context alone).

    python learning/run_ts.py case_export [--cases <id> ...]

### R107 · `run_ts.py judge_step_readout` — a stage C select readout judged also at the 2 s rows between Δ steps (2026-11-24)

The user, 2026-11-24 ("做", after the records' census: a 4 s judge misses 7.6 % of the recorded loss events): the
loop judges separation once a Δ step (4 s), the flown states are on the 2 s rows. A judge of every 2 s row that leaves
the separation mask and the traffic features on the Δ rows changes nothing before a window's first loss, so one flight
of the select readout (draw 0, as `round_readout.read_batch`) gives the loop's end and the 2 s judge's exactly: each
2 s row between two Δ rows is judged with the one judge (the commanded aircraft at its state, R and G of the words of
the Δ step it flies in, the recorded aircraft at their rows, a recorded arrival's last step its last row); a loss that
holds the commanded aircraft (``recorded_losses`` ``commanded`` only) ends the window there. The check: the same code
at the Δ rows finds the loop's first loss and no other (``check_mismatches``); a numbered round's readout equals its
``round.json`` (``readout_is_rounds``). CPU workers, a clean tree; writes ``config.json`` and ``judge_step.json``
(by airport and summed: outcomes at 4 s and 2 s, the windows changed by kind, the lost windows lost earlier).

    OMP_NUM_THREADS=1 python learning/run_ts.py judge_step_readout --campaign <stage C campaign> --round start|<r> \
        --out <a new directory> --workers 4

The rows judged end at the last row in the air; an aircraft the executor ended `landed` between two Δ rows is judged at
its last state over its threshold (threshold rules only), as a 2 s loop would; the Δ rows keep the loop's judgements.
First reads (2026-11-24, select 1000 windows, `post_grpo_c_edges2_from_cont2_r20_20261123`): the start 76.5 → 76.1 %
landed (4 windows, departure–arrival), round 7 78.1 → 77.8 % (3); check 0 mismatches, round 7's readout its round's.
(A first version judged the landed aircraft's last state as in the air and read 75.0 / 76.5 %: superseded.)

### R108 · `run_ts.py add_record_fields` — add fields to a record written before they existed (2026-11-28)

The user 2026-11-28: a default is the newest design and no reader fills a field a record does not hold. Stage C's
`round_loop.settings_of` and resume (`open_campaign`), stage D's `multi_settings_of` and the prior's
`prior_choice.recorded_train_config` refuse a record without a field by name (`campaign.record_fields.MissingFields`,
a `ValueError`: the backend's Solve worker reports it). When such a record is needed, this runner adds the fields to a
stage C or D `campaign.json` (`inputs.settings`) or a prior run's `config.json` (`train_config`):
`--add NAME` writes the value the record read as before 2026-11-28 (`BEFORE_ADDED`, frozen from the dataclass defaults
then), `--add NAME=VALUE` a JSON value. A field already held or not a field is refused; the record must read after the
addition; every refusal comes before any write. Each addition is appended to `record_fields_added.json` beside the
record (time, git state, file, values). Checked 2026-11-28 on copies of four real records (two stage C, one stage D,
one prior run): filled, they read under the new code exactly as the originals under the old code. Adding a field to a
real record is a data write: on the user's word.

### R110 · `run_ts.py hard_windows` — the hard list: the train windows a stage C model lands in few of its runs (2026-12-28)

The user 2026-12-28: 80 % of a round's windows come from the hard ones, drawn with every kind. The runner reads each
real window of the train days that does not open inside a loss of separation (`round_readout.readout_pool`) `--draws`
times (8) with a round's model of a stage C campaign, under that campaign's settings and the readout's numbers; a window
landed in at most `--most-landed` runs (2) is hard. Worker processes (`Speakers`), one task a batch with all its runs;
each task releases the flights' kept series. Progress every 40 batches; no resume. It opens the train days alone, and
writes `hard_windows.json` (`ts-hard-windows-v1`: the campaign, the round, its checkpoint's sha256, every window with
its airport and its landed count, the counts by airport) in a new directory. A clean tree unless `--smoke`.

    OMP_NUM_THREADS=1 python learning/run_ts.py hard_windows --campaign <stage C campaign> --round <r> \
        --out <a new directory> --device cpu --speak-workers 5

The campaign takes it with `campaign_train --stage C --hard-list <hard_windows.json> --hard-windows-real … -a … -d …
-b …` beside its `--windows-<kind>`. The file's bytes are part of the settings: a resume with another file, a list
with a flight the train split does not hold and, for a formal campaign, a smoke's list are refused by name. A round's
``draw`` record holds the plain windows' counts and, under ``hard``, those of the list and the place of its first
window. `--teach-lr` adds the taught pass (training.md §5); its record is the pass's ``taught``.
(R109 is the number of a runner on the unmerged branch `learn_executor`.)
