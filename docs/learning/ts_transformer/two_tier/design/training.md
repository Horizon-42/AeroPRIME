# Training: data, pre-training, post-training

**Summary.** The prior is trained in three phases. Pre-training teaches it, by teacher forcing, the instruction
sequences that the labeller read from observed tracks and that the executor lands. Then two phases of post-training
with GRPO run it in closed loop in traffic windows of recorded traffic: the first commands one aircraft of each window,
the second several at once. The thesis describes this in Methodology, "Training" (`mtd:training` to
`mtd:post-objective`), and Implementation, "Data Pipeline" and "Reinforcement Fine-Tuning". In the code the phases are
called stage B (pre-training), stage C (one commanded aircraft) and stage D (several commanded aircraft); stage A is the
labelling.

Paths are relative to `learning/ts_transformer/` unless they start with a lane (`data_pipe/`, `simulation/`).

---

## 1 The instruction dataset

**Signals.** From the harvest's arrival slices (`data_pipe/trajectory_data_process/`), each flight becomes a series of
rows every 2 s on the UTC clock (all aircraft of a scene share the rows). The ground speed, track and path angle of a
row come from a least-squares fit of the velocity over 15 s centred on it. The rows start at the first sample and are
never extrapolated (`learning/ts_transformer/experiments/instruction_signals.py`, `data_pipe/labeller/signals.py`).

**Open-loop reading** (`data_pipe/labeller/read.py`). The labeller smooths the track over 6 s and the height and speed
over 10 s, then reads, on the 2 s rows:

- the runway: the runway that the flight crosses; a flight with go-arounds is read approach by approach;
- the heading: the 5° class of the track one lead later; a new value when that track leaves the value in force by more
  than half a step;
- the altitude and angle: piecewise-straight fits of the height (tolerance 10 m); a *level* is a piece of at least
  20 s within 25 m or within 0.5° of flat; the angle class of each descent or climb;
- the speed: piecewise-straight fits of the ground speed (tolerance 1.5 m/s); a hold is at least 20 s with an
  acceleration of at most 0.1 m/s²; from the capture of the final, "unspecified", unless a hold of at least 30 s ends
  more than 5 NM before the threshold;
- the go-around: a low pass near the runway (within 500 m of the centreline, 10 km before to 3 km after the
  threshold, at most 600 m high) followed by a climb of at least 150 m.

The values read on the 2 s rows are then put on the grid of instruction steps $\Delta$ apart
(`vocabulary.interval`): each value goes to the nearest step; a step says a value only where it differs from the value
in force. Repeated values become "unchanged". Every step is checked against the grammar.

**Closed-loop reading** (`data_pipe/labeller/closed_loop.py`). The executor flies the read sequence from the first
predicted step, past the end of the observed track, until the flight ends. While it flies, the reading adds
corrections so that the flown path stays with the observed one:

- lateral: one heading class (5°) toward the observed path when the predicted cross-track error exceeds 30 m (15 m while
  "no level-off" is in force); on the lined-up final the error is taken from the runway centreline;
- vertical: the next steeper or shallower descent class when the height error exceeds 15 m (7.5 m on the final), two
  classes beyond twice that; only while a descent class is in force; on the final the error is taken from the
  published glidepath;
- the speed is never corrected.

The outcome of each flight is the landing judge's (`executor.md` §6). Pre-training uses the sequences that landed.

**The artefact.** The labelled sequences, their signals, the vocabulary spec, the candidate runways and the closed-loop
sequences of each split and $\Delta$ are written once, with a conformance sample that every reader checks
(`instruction_language/v24_20261101`: spec `ts-instruction-spec-v10`, reading `instruction-v8`). Inputs are scaled by
fixed constants only, so no statistic of the data leaks between splits.

## 2 Splits and leakage

The flights are split by operating day — the day of the landing, starting at 09:00 UTC — never flight by flight
(`data_pipe/scenes/day_split.py`). The 90 days are dealt once by a hash of the seed and the date: 14 test, 14
validation, 9 selection and 53 training days; the deal is committed (`day_split_20260924.json`) and a harvest of other
days is refused.

- **Training days** train. **Selection days** stop the training and choose the models (the best epoch, the best
  round). **Validation days** give each stage's readout. **Test days** give the final comparison.
- Test days are sealed: a reader of the development splits that reaches a test day raises `SealedDay`. Only a separate
  test artefact holds them.
- The validation days are read once for each model and stage, and the test days once for each model and reader: a
  reader writes an atomic claim first, and a second read is refused (`prior/checkpoint.py` `claim_validation_read`,
  `data_pipe/labeller/test_reads.py`).
- KAUS is the held-out airport: its test artefact is built from its own harvest.

## 3 Traffic windows

A traffic window is built around an *anchor* aircraft, from the recorded traffic of its airport and day
(`traffic_windows/scene.py`, `traffic_windows/multi.py`). The window starts at the anchor's first recorded row; $t_0$ is the anchor's first
predicted step. The windows are not the model's own: they are built in the data lane (`data_pipe/traffic_windows`), from
the data alone, before any executor or vocabulary is used, and the optimizer flies the same windows (outline §4 item 10;
architecture plan step 4). Which commanded aircraft the model can fly is the model's own (`campaign/flyable.py`).

- **Commanded aircraft.** In the first post-training phase, the anchor alone. In the second, the anchor; every flight
  whose first row is within the span $T_{\mathrm{w}}$ (5, 10 or 20 min) after the anchor's, which joins after its own
  16 s of observation; and every flight already airborne at $t_0$, which is *taken over* at $t_0$ (its rows from its
  first predicted step to $t_0$ given; its time limit that of the flight not taken over less those rows' time,
  executor §5).
- **Recorded aircraft.** Every other aircraft in the air replays its record.
- A window closes when every commanded aircraft has ended.

The window kinds (`traffic_windows/kinds.py`; every shift is a whole number of $\Delta$):

| Kind | What changes |
|---|---|
| real | nothing |
| A | a flight from another time (at least 1 h away) inserted, its landing within ±180 s of the anchor's; a stage D campaign with `a_without_opposite` (D306, off by default) draws none whose runway's course is more than 135° from the anchor's recorded runway's |
| D | the aircraft next ahead of the anchor moved in time by up to ±120 s (never 0) |
| B | the anchor's start moved: its track turned up to 15°, its height up to 300 m, its speed up to 10 % |
| compressed | the other commanded aircraft moved toward the anchor: their time offsets multiplied by $c \in [0.8, 1)$; the *compressed further* windows use $c \in [0.6, 0.8)$ |

A window is left out when a commanded aircraft, on its record at its first predicted step, already loses separation
that it would be responsible for.

## 4 Pre-training

The base model learns by teacher forcing on the landed closed-loop sequences of the training days
(`prior/train.py`, runner `prior_holdout`). The whole sequence is encoded in one pass, and each head reads the true
values of the earlier primitives of its step:

$$
\mathcal L_{\mathrm{pre}}(\Theta) = \sum_{i=i_0}^{T} \sum_{q \in \mathcal Q}
  -\log P_\Theta\big(u_i^q \mid (\boldsymbol\kappa, \bar u, \mathbf a, \mathbf c)_{\le i},\ u_i^{<q}\big).
$$

The masks in pre-training are the model's own only: padded runways, and "unchanged" and "go-around" at the first
predicted step. The loss of a batch is divided by its number of predicted steps.

Each size A–E gets its own learning rate from a range test (the learning rate rises exponentially; the choice is a
tenth of the rate at the smallest smoothed loss) and trains 120 epochs with a cosine schedule; the epoch with the
smallest selection-day loss is kept. The size with the fewest parameters whose score is within twice the seed scale of
the best is chosen: configuration A.

## 5 Post-training

**A round** (`campaign/grpo_round.py`, `campaign/round_loop.py`, stage D `campaign/multi_round.py`). Each round draws
windows of the training days by kind, flies each window $M$ times from its start, and updates the prior with the
outcomes. In a run, the speaker draws the instructions of the commanded aircraft, the C++ executor flies them, and the
separation judge checks every step; the recorded aircraft replay their records. Each commanded aircraft draws its own
stream of uniform numbers in each run, so the runs of a group differ only in these numbers. A pool of worker processes
flies the windows in parallel.

**Separation.** The judge applies the IFR rules of FAA JO 7110.65BB (`simulation/traffic_scene/separation.py`,
`runway_schedule.py`): $D_{\mathrm h}$ = 3 NM radar separation (more behind a heavier wake class, and the rules of
dependent and independent parallel runways), $D_{\mathrm v}$ = 1 000 ft. A loss of separation has a *responsible*
aircraft (`simulation/traffic_scene/separation.py`, `multi/separation.py`): the follower in trail on one final or on
dependent parallels; the joining aircraft against one established on its final; both when neither is established. A
commanded aircraft answers for a loss with a recorded one also when only the recorded one is responsible, unless the two
records lost separation there too (then the loss is in the data and counts for nobody). The anchor of a window B is
always responsible. An aircraft that is responsible for a loss is *silent* from then on: it says only "unchanged", and
its steps after the loss are not counted in the loss of the update.

**The speed mask** (`simulation/vocabulary/speed_mask.py`, applied by `campaign/window_loop.py`; the campaign's
setting `speed_mask`). It acts on the speed column of a commanded aircraft when the aircraft and the aircraft next ahead
of it on the approach clock (on its runway, or one separated as one) are both established on their finals and the
leader moves toward its threshold. Both are predicted to the time when the leader crosses its threshold, each from its
present speed along its course toward a speed target at the executor's rate (`speed_accel_max_mps2`), holding the
target once reached. A word is masked when its predicted gap is less than the distance the rules require; when every
predicted word would be, none is masked. Three rules (the third, `separation`, replaces this mask by the separation
mask below):

- `crossing` (the default; every campaign before D307): only while the commanded aircraft is more than 5 NM
  (9,260 m) from its threshold; the gap at the leader's crossing; the leader holds its present speed; "unchanged" and
  "unspecified" are never masked.
- `least-gap` (D307, the user 2026-11-14): at every distance; the least gap from now to the leader's crossing (its
  first point is the present, its last the crossing). Every word is predicted: a speed value is its own target,
  "unspecified" the pilot's own speed as the executor flies it (the middle of the speed gate's window of the flown type
  at the aircraft's mass, as a true airspeed at its present height: `Loop.unspecified_speed`, executor §7), "unchanged"
  the target in force. The leader heads for its target in force (a commanded leader) or for its type's own speed (a
  recorded leader at its type's maximum landing mass, or a commanded one before its first word). A leader whose type
  publishes no approach speed, or one in a go-around, holds its present speed; the rows where the mask acted with such
  a leader are counted (`WindowResult.speed_mask_held_rows`; a round of a `least-gap` campaign records both counts).
  Only the mask reads the approach speeds: the prior's inputs are unchanged. The leader's future track is never read.
  Stated approximations: a constant rate, no turn or wind, the ground speed along the course equal to the true
  airspeed, and the true airspeed of "unspecified" held at the present height (both aircraft descend, so both end a
  little slower than predicted).

**The separation mask** (D310, the user 2026-11-16; `simulation/vocabulary/separation_mask.py`, applied by
`campaign/window_loop.py` through the speaker's per-column caller masks, prior §4; the rule `separation` of the setting
`speed_mask`, under which the speed mask permits every word). It acts on every row a commanded aircraft draws after its
first predicted step, unless the aircraft is silent. Each candidate row (heading, altitude, angle, speed) is predicted
$H = 96$ s ahead (`HORIZON_S`, a constant) from the present state, sampled every Δ. The commanded aircraft turns toward
the word's track at the executor's largest turn rate, moves toward the word's speed at `speed_accel_max_mps2` (a speed
word is its own target, "unspecified" the pilot's own speed as in `least-gap`, "unchanged" the word in force), and
climbs or descends at the angle class's nominal angle until it reaches the level. Each other aircraft holds its track
and vertical speed, moves toward the speed target of `least-gap`, keeps its runway and G, and leaves the scene once it
crosses its threshold. Only the present state is read: no record's future, no aircraft that joins later, no other
commanded aircraft's words of the same row. Each predicted time is judged by the judge's single-pair rule
(`traffic_scene.separation.pair_rule`), with "established" recomputed from the predicted position and track
(`vocabulary.established.established_at`) and the wake minimum at a leader's threshold crossing. A loss counts only when
the aircraft answers for it: it is responsible, or (stage D) the partner is a recorded aircraft and either one is
responsible; the stage D exception for a loss in both records is not read.

The three groups of columns, heading, vertical (altitude and angle) and speed, are restricted in an order: heading,
vertical, speed; for an aircraft established on its final at the start of the row and not in a go-around: speed,
vertical, heading (in trail on one final the heights do not count, and heading first would push the follower off the
final). Tier $k$ frees the first $k$ groups of the order to avoid the loss and holds the others "unchanged"; the heading
column, drawn first, is free in every tier. A heading word is permitted when some row under the tier's freedom is not
lost; the tier is the first one that leaves a heading word. The later columns are masked after the words drawn before
them, under the same freedom. "Some row" is sought only among the words the other masks and the grammar permit, so every
permitted word has a lawful completion that is not lost, and no column is left empty. When no tier leaves a heading
word, nothing is masked. Each window result counts the rows by tier (`WindowResult.separation_tier_rows`, in the order of
`TIERS`, the rows with no tier last); `speed_mask_rows` counts the rows where the mask acted. Stated approximations: no
wind, a constant turn rate from the start of the turn, the angle at once, constant rates of speed change, the other
aircraft on straight lines.

**Reward.** The landing term of an aircraft is $r_{\mathrm{land}} = 0.9^{\xi}$ if it lands and is responsible for no loss
of separation, else 0; $\xi \le 2$ is its number of go-arounds (a third is masked) (`post/reward.py`). With several
commanded aircraft, aircraft $a$'s credited reward adds the landing terms of its conflict partners $\mathcal P_a$ — the
commanded aircraft that lost separation with it in any run of the window, whichever was responsible:
$\tilde r_a = r_{\mathrm{land},a} + \sum_{p \in \mathcal P_a} r_{\mathrm{land},p}$ (`multi/credit.py`).

**Group advantage** (`post/branches.py`, `campaign/round_pass.py`). The $M$ runs of a window form a group; each commanded
aircraft has its own advantage.

- If the credited rewards differ: $\hat A_j = (\tilde r_a^{(j)} - \bar{\tilde r}_a)/\sigma_a$ (population standard
  deviation).
- If they are tied above 0 (second phase only): $\lambda_{\mathrm{smooth}}(r_{\mathrm{smooth}} - \bar r_{\mathrm{smooth}})
  + \lambda_{\mathrm{cap}}(r_{\mathrm{cap}} - \bar r_{\mathrm{cap}})$. The smooth term is minus the number of reversals
  of the heading and angle instructions (`post/turns.py`). The capacity term, given only where the aircraft landed in
  every run, is $-\max(0, \min(t - t_{\mathrm{lead}} - (1+k)g,\ c\,g))$, with $t_{\mathrm{lead}}$ the landing of the
  leader on the same or a close parallel runway and $g$ the minimum landing interval at the follower's threshold speed
  (`multi/spacing.py`); the threshold stagger of a parallel runway is taken out of $t$.
- If all runs lost separation (second phase only): $\lambda_{\mathrm{surv}}(t_{\mathrm{loss}} - \bar t_{\mathrm{loss}})$, a
  later loss is better.
- The margin shortfall (second phase only, a setting not in the thesis, 0 by default; see below), in a tied group whose
  aircraft landed in every run or lost separation in every run: $-\lambda_{\mathrm m}(s_j - \bar s)$, added to the
  terms above where they apply.
- Otherwise the group gives no sample.

**The margin shortfall** $s$ (`campaign/window_loop.py` `_shortfall`, `post/branches.py` `shortfall_advantages`). The
judge gives each pair its *margin*, the separation held as a share of the minimum (`separation.Judged.margin`; a loss
below 1). With a band $k_{\mathrm m} > 0$ (`shortfall_margin`), at each judged step in which a commanded aircraft drew
instructions and is not silent, it is charged $\Delta \cdot \max\big((1 + k_{\mathrm m}) - \text{margin}\big)$ over the
pairs inside the band that it would answer for (by the rule of a loss, recorded or commanded partner); a pair it does
not answer for costs it nothing. At the step of its own loss it is charged the whole band,
$(1 + k_{\mathrm m})\,(\Delta + \max(0, t_{\mathrm{end}} - t))$, with $t_{\mathrm{end}}$ the end of its record in the
window: this end is the same in every run, so an earlier loss costs more and a run without the loss costs least. $s$ is
the sum over the run, in shares of the minimum × s. The term is given only with $\lambda_{\mathrm m} > 0$
(`shortfall_weight`), and not in a group with a run that ended otherwise (a timeout, a failed landing) or with landings
and losses mixed: under the conflict credit equal rewards do not mean equal ends. It never reorders an aircraft's
outcomes. In a group lost in every run it counts the time of the loss, as $\lambda_{\mathrm{surv}}$'s term does.

The tied terms are not divided by a spread, so they never outweigh a difference of outcome. Their weights $\lambda$ are
set so that each tied term gives a quarter of the advantage of the differing groups in one round of the phase's start
model; the round records the sums for this (`reversal_deviation`, `waste_deviation`, `late_deviation`,
`shortfall_deviation`, `outcome_push`), and the weights are settings.

Every instruction that run $j$ issued from the aircraft's first predicted step to its end (or its loss of separation)
takes $\hat A_j$. A window whose commanded aircraft failed in all $M$ runs gets `failed_extra_draws` more runs.

**Failed windows flown again** (second phase only, a setting not in the thesis, 0 by default; `campaign/multi_replay.py`).
With `replay_windows` $N > 0$, round $r > 0$ flies, after its own windows, at most $N$ windows of round $r-1$'s own draw
in which a commanded aircraft did not land in one or more runs (the round record's `speaking.unlanded`). They are chosen
with numbers of the replay's own, rebuilt from their stored records (`traffic_windows.fixed_sets.rebuilt` on the split as the draw chose, `multi_replay.DrawnWindows`) and appended, so the own
draw and its numbers do not change; a window is flown again once only, with the round's model and new run numbers. The
draw's record holds the count (`replayed`).

**Loss** (`post/loss.py`). Over the counted steps $\mathcal C$ of an update, each primitive separately:

$$
\mathcal L = -\frac{1}{|\mathcal C|}\sum_{(j,i)\in\mathcal C}\sum_{q}
  \mathrm{clip}_{\mathrm{dual}}\Big(\min\big(\rho_{j,i}^q \hat A_j,\ \mathrm{clip}(\rho_{j,i}^q, 1-\varepsilon, 1+\varepsilon)\hat A_j\big)\Big)
  + \beta\,\frac{1}{|\mathcal C|}\sum_{(j,i)\in\mathcal C}\sum_{q}\big(e^{\delta_{j,i}^q} - \delta_{j,i}^q - 1\big)
  + w_{\mathrm{data}}\,\mathcal L_{\mathrm{pre}}
$$

- $\rho_{j,i}^q$ is the ratio to the model frozen at the start of the round's training pass (`PassStart`), each value's
  probability recomputed under the masks it was drawn under (`train.masked_log_probability`), with dropout off.
- The dual clip bounds the loss of a negative advantage at $3\hat A_j$ (second phase).
- $\delta_{j,i}^q = \log\pi_{\mathrm{base}} - \log\pi_\Theta$ (the KL estimate to the base model).
- $w_{\mathrm{data}}$ adds the pre-training loss on sequences of the training days (0 in the formal runs).
- An update holds several groups; it is computed in memory pieces, each piece's loss divided by the counted steps of the
  whole update, so the summed gradient is the update's. A piece holds whole windows and is cut to its own longest
  sequence (a step reads only the steps before it). Pieces are `windows_per_piece` windows each, or with `piece_gib`
  packed longest window first within that many GiB of estimated GPU memory, $c_0 + c_1 BR + c_2 BR^2$ ($B$ sequences,
  $R$ steps), the coefficients fitted once in the campaign's profile (`multi_profile`). The test MC9
  (`tests/test_multi_joint.py`) holds the gradient the same under every cut; no run checks it.

**Selection.** A round's model is read on the selection days; the chosen round is read once on the validation days
(`campaign_validation`).

**The formal settings** (code defaults in brackets where they differ):

| Setting | Phase 1 (stage C) | Phase 2 (stage D) |
|---|---|---|
| Start | base A | phase 1, round 45 (through D270 r125 → D297 r11 → D298) |
| Windows | real, A, D, B: 1 000 each; no compressed | real, A, D, B: 400 each; compressed 800; compressed further 800 |
| Spans $T_{\mathrm w}$ | — | 5, 10, 20 min |
| Runs per group $M$ | 8 | 4 [8] |
| Learning rates | prior $3\times10^{-5}$, traffic module $3\times10^{-4}$ | the same |
| $\varepsilon$, dual clip | 0.2, — | 0.2, 3.0 [—] |
| $\beta$ (KL) | 0.04 (fixed in stage C) | 0.01 [0.04] |
| $w_{\mathrm{data}}$ | 0 [1.0] | 0 |
| $\lambda_{\mathrm{smooth}}, \lambda_{\mathrm{cap}}, \lambda_{\mathrm{surv}}$ | — | 0.019, 0.0077, 0.082 [0] |
| $k$, $c$ (capacity) | — | 0.2, 1 [0, none]; leader reference [record] |
| Gradient norm clip | — | 20 [none] |
| Extra runs of a failed window | — | 4 [0] |
| Speed mask | `crossing` | `crossing` |

Phase 2 of the thesis is campaign `multi_d298_leader_cap1_e1_from_d297_r11_20261110`; phase 1 is
`post_grpo_a_ifr_lr3_nodata_20261102` and its continuation `…_r48_…`. Phase 2 uses neither the margin shortfall nor
the replay. The first campaign with them (D303, `multi_d303_shortfall_replay_from_d300_r9_20261111`) starts from
D300's round 9 (D298's settings with $\beta = 0.001$) and sets $k_{\mathrm m} = 0.2$, $\lambda_{\mathrm m} = 0.048$,
$\lambda_{\mathrm{surv}} = 0$, $N = 800$.

## 6 Public interface

- The instruction artefact and its readers (`data_pipe/labeller/artefact.py`, `prior/source.py`).
- The day split (`data_pipe/scenes/day_split.py`).
- The traffic windows (`traffic_windows/scene.py`, `traffic_windows/multi.py`) and the window lists (`post/window_lists.py`).
- A campaign: its `campaign.json` (settings, rounds), one directory per round with its checkpoint and readout; the
  settings classes `campaign/round_settings.py` (`Settings`) and `campaign/multi_settings.py` (`MultiSettings`).

## 7 Key code

| What | Where |
|---|---|
| The open-loop and closed-loop reading | `data_pipe/labeller/read.py`, `data_pipe/labeller/closed_loop.py` |
| The day split | `data_pipe/scenes/day_split.py` |
| Pre-training (loss, schedule, range test) | `prior/train.py`, `experiments/prior_holdout.py` |
| The windows and their kinds | `traffic_windows/scene.py`, `traffic_windows/kinds.py`, `traffic_windows/multi.py` |
| The separation judge and responsibility | `simulation/traffic_scene/separation.py`, `multi/separation.py` |
| The landing term, credit, capacity, reversals | `post/reward.py`, `multi/credit.py`, `multi/spacing.py`, `post/turns.py` |
| Groups and advantages | `post/branches.py`, `campaign/round_pass.py` |
| The margin shortfall: each pair's margin, the count in the loop, the tied term | `simulation/traffic_scene/separation.py` (`step_judged`), `traffic_windows/judge.py`, `campaign/window_loop.py` (`_shortfall`), `post/branches.py` (`shortfall_advantages`) |
| Failed windows flown again | `campaign/multi_replay.py`, `campaign/grpo_round.py` (`SampledRound.unlanded`) |
| The speed mask: its two rules, the speed targets, the pilot's own speed | `simulation/vocabulary/speed_mask.py` (`speed_check`, `least_gap_check`: the inputs), `simulation/vocabulary/cpp/src/speed.cpp` (`speed_word_mask`, `least_gap`), `campaign/window_loop.py` (`_speed_masks`, `_targets`), `simulation/executor/speed.py` (`unspecified_tas_mps`) |
| The separation mask: the prediction, the tiers, the column masks | `simulation/vocabulary/separation_mask.py` (`Context` :105, `predict_partners` :199, `RowCheck` :233, `column_masks` :307), `simulation/vocabulary/cpp/src/separation.cpp` (`Scene::predict` :116, `RowJudge::of` :174, `RowJudge::heading_column` :484), `campaign/window_loop.py` (`_separation_columns` :558, `_row_check` :589), `traffic_scene/separation.py:186` (`pair_rule`), `vocabulary/established.py:19` (`established_at`) |
| The loss (clip, KL, data term, pieces) | `post/loss.py` |
| A round; the campaigns | `campaign/grpo_round.py`, `campaign/round_loop.py`, `campaign/multi_round.py` |
| The settings and their defaults | `campaign/round_settings.py`, `campaign/multi_settings.py` |
