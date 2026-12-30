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
row come from a least-squares fit of the velocity over 15 s centred on it. Under the air frame the wind of the MADIS
wind field at each row is taken out, so the heading and the indicated airspeed are read (`labeller.air`). The rows start
at the first sample and are never extrapolated (`experiments/instruction_signals.py`, `data_pipe/labeller/signals.py`).

**Open-loop reading** (`data_pipe/labeller/read.py`, the labeller's first pass). The labeller smooths the track over
6 s and the height and speed over 10 s, then reads, on the 2 s rows, words that say the value one step later:

- the runway: the runway that the flight crosses; a flight with go-arounds is read approach by approach. A share of the
  flights (40 %, `decoy_share`) is first told a *decoy*: another runway in use at the airport within 30 min of the
  landing, within 90° of the own runway's course, switched to the own runway before the flight joins its final
  (`labeller.decoy`). The flight flown is the same; the sentence says a change of runway, so a speaker learns to say one;
- the heading: the class and position of the heading one step later; a new word where it leaves the word in force;
- the altitude, outside level runs: the path angle of the joined line over the next step (from this row's height to
  the height one step later, `interval.step_angle_deg`), said as an angle class and position; a new angle only where it
  differs from the one in force by `angle_hold_deg` (0.1°) or more. Past the end of the observed track the height goes
  on along the final's line (never below the runway), or level at the last step's slope where the track ends level
  (`interval.step_target_m`, one function for the open loop, the Δ grid and the corrector). The last word is the final's
  angle (`FinalLine`);
- the altitude, in a level run: a step whose mean vertical speed over 8 s is at most 1 m/s and whose height changes by
  at most 8 m is level; a run of at least 2 such steps (16 s) is said as the level class of $T$, the joined line's
  height at its first row (a single level step is said as an angle). The level class is said from where the capture
  starts: back from the run's first row while the joined line lies within $v^2/a_c$ of $T$ ($v$ the vertical speed
  toward $T$; `labeller.vertical.capture_start`), as the executor's capture starts where $v$ reaches
  $\sqrt{a_c |T - h|}$. Inside the run a row whose observed height is more than 10 m from $T$ says a new position;
- the speed: piecewise-straight fits of the speed (tolerance 1.5 m/s); a hold is at least 20 s with an acceleration of
  at most 0.1 m/s²; read to each approach's end;
- the go-around: a low pass near the runway (within 500 m of the centreline, 10 km before to 3 km after the threshold,
  at most 600 m high) followed by a climb of at least 150 m; its row is the first whose target climbs more steeply than
  `level_angle_deg` over the one before.

The words read on the 2 s rows are put on the grid of instruction steps $\Delta$ apart (`vocabulary.interval`): each
word goes to the nearest step, and the angle is computed again over $\Delta$ (`on_interval`). Every step is checked
against the grammar.

**Closed-loop reading** (`autopilot/closed_loop.py`, `simulation/executor/corrector.py`, the second pass). The executor
flies the open-loop words from the first predicted step, a step at a time, past the end of the observed track, until
the flight ends. At each $\Delta$ row the reading finds the matched point on the observed path, says the observed words
it has reached, and adds corrections; the labelled sentence is the one flown:

- **heading**: at every row the heading toward a reference point 2 000 m ahead (`LATERAL_LOOKAHEAD_M`): on the final
  (the observed aircraft lined up on its final descent) from the course plus the drift toward the centreline; before
  it, from the observed word's track toward the observed path;
- **altitude, outside level runs**: the angle of the straight line from the flown height to the observed height one
  step later, over the distance one step flies; on the final the angle to the published glidepath's point at the
  threshold, over the distance left. It is turned from the flown path angle by at most what the full normal
  acceleration turns in one step, within 0.7 of the flyable angles, and clamped into the angles the masks permit (the
  procedure masks of `approach-v9` with the terrain rules, read after the row's heading word). Where no angle is
  permitted, the row says the level class of the height the angle would reach;
- **altitude, in level runs**: the observed level class at the observed $T$, clamped into the masks' bounds;
- **speed**: the observed word, held within the speed masks (`vocabulary.md` §5.3): a word below the floor plus its
  margin, or (on the final) above the ceiling, is replaced by the nearest class within them, its position kept inside
  rule 107's part.

A sentence is refused where a captured level (within 10 m of $T$ and the vertical rate within 1 m/s,
`DUE_ERROR_MAX_M`) is later left by more than 10 m (`corrector.due_errors_m`). The executor flies each flight at a
share of its ability (`ability_share` 0.7, every varied value at its floor; the normal acceleration at its full value);
a flight refused or not landed is flown again at 0.8, 0.9 and 1.0. The outcome of each flight is the landing judge's
(`executor.md` §7). Pre-training uses the sequences that landed.

**The artefact.** The labelled sequences, their signals, the vocabulary spec, the candidate runways, the decoy roster
and the closed-loop sequences of each split and $\Delta$ (2, 4 and 8 s) are written once, with a conformance sample
that every reader checks (spec `ts-instruction-spec-v15`, reading `instruction-v12`, sentences
`ts-instruction-sentences-v10`, closed loop `ts-instruction-closed-loop-v16`). Inputs are scaled by fixed constants
only, so no statistic of the data leaks between splits.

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

The base model learns by teacher forcing on the landed closed-loop sequences of the training days at $\Delta = 8$ s
(`prior/train.py`, runner `prior_holdout`). The whole sequence is encoded in one pass, and each head reads the true
words of the earlier columns of its step:

$$
\mathcal L_{\mathrm{pre}}(\Theta) = \sum_{i=i_0}^{T} \Big[ \sum_{q \in \mathcal Q}
  -\log P_\Theta\big(c_i^q \mid \cdot,\ u_i^{<q}\big)
  + \sum_{q \ne \mathrm{rwy}} \Big( \mathbb 1[c_i^q = \bar c_i^q]\, \mathrm{BCE}\big(\pi_i^q, \text{said}_i^q\big)
  - \text{said}_i^q \log f_i^q(p_i^q) \Big) \Big].
$$

The class terms are the cross entropy of each column; the position terms (`prior.md` §4) are the binary cross entropy
of "a new position is said" at the rows whose class is unchanged, and the negative log density of the position said,
untruncated. Every weight is 1. The masks in pre-training are the model's own only: padded runways, and "unchanged"
and "go-around" at the first predicted step. The loss of a batch is divided by its number of predicted steps.

Each size A–E gets its own learning rate from a range test (the learning rate rises exponentially; the choice is a
tenth of the rate at the smallest smoothed loss) and trains 120 epochs with a cosine schedule; the epoch with the
smallest selection-day loss is kept. The size with the fewest parameters whose score is within twice the seed scale of
the best is chosen (configuration A); the chosen size is checked at ½ and 2 times its rate. The base is then read on the
selection days by free generation (§5's speaker, contract `approach-v10`, 200 flights per airport, 2 draws each), and on
the validation days once.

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
aircraft (`simulation/traffic_scene/separation.py`, `traffic_windows/answering.py`): the follower in trail on one final or on
dependent parallels; the joining aircraft against one established on its final; both when neither is established. A
commanded aircraft answers for a loss with a recorded one also when only the recorded one is responsible, unless the two
records lost separation there too (then the loss is in the data and counts for nobody). The anchor of a window B is
always responsible. An aircraft that is responsible for a loss is *silent* from then on: it says only "unchanged", and
its steps after the loss are not counted in the loss of the update.

**The masks of post-training** are a mask contract (`vocabulary.md` §4; the campaign's setting `mask_contract`,
`approach-v10` by default; the contracts stages C and D train under are named when those stages are rebuilt for the
angle and level classes). This section holds the rules that read other aircraft or the executor: the speed masks and
the separation mask.

**The motion** (`simulation/vocabulary/masks/motion.py`, `Motion`; the user 2026-11-19: the masks are bound to no
executor spec) is what the masks know of how a commanded aircraft moves: the largest turn rate, the largest bank and
the speed change rate of the executor that flies it, each flight its own (`Executor.flight_params`, the window loop's
`motions`; a recorded aircraft the executor spec's). For a limit that the executor's spec does not set, the
vocabulary's measured value stands for it (`Motion.measured`).

**The speed floor** (the general group, rule 101; `masks/speed.py` `speed_floor_checks`, applied by
`campaign/speaking_loop.py`): a flight that says its row may say no speed value below the lower edge of its flown type's
speed window at its mass, as a true airspeed at its height at the start of the row (`ApproachWindow.floor_tas_mps`,
executor §7) plus a margin of 1 m/s (`SPEED_FLOOR_MARGIN_MPS`, the user 2026-12-01: a word just above the edge is
flown up to 0.7 m/s under it at the threshold, and the judge's speed gate fails it); "unchanged" and the values at or
above it are permitted; a type with no published approach speed has no floor. The closed-loop labelling holds every
speed word in force within the same floor and, on the final, the same ceiling (`autopilot/closed_loop.py`, THE SPEED
BOUNDS).

**The speed ceiling** (rule 106, the user 2026-12-01; `masks/speed.py` `speed_ceiling_checks`, applied by
`campaign/speaking_loop.py`): a flight that says its row, inside the procedure region of the final of its runway in
force before the row and not in a go-around, may say no speed value above the upper edge of its type's speed window at
its mass (`ApproachWindow.ceiling_tas_mps`; as an indicated airspeed under the air frame), and no "unchanged" while the
value in force is above it (a row the caller holds to "unchanged", a silent aircraft's, keeps it). No ceiling outside
the final, and none for a type with no published approach speed.

**The speed target** (rule 107, the user 2026-12-07; contract `approach-v10`, the default; `masks/speed.py`
`speed_target_part`, applied by the speaker under the bounds the speaking loop gives it): rules 101 and 106 test a
class's speed, the middle of its band; the speed flown is that speed moved by the position in the band, up to half a
step. Rule 107 keeps the target within the same floor (with its margin) and, where the ceiling binds, the same ceiling:
a new speed position is drawn in the part of the band between them, and a position held outside it is said again.
Under `approach-v9` (rules 101 and 106 alone) 68 of the 73 landing failures over the window's upper edge on the select
days said a class within the ceiling and a position past it.

**The separation mask** (D310, D311, D317, D319, D320, D321, the user 2026-11-16 to 11-18;
`simulation/vocabulary/masks/separation.py`, applied by `campaign/window_loop.py` through the speaker's per-column
caller masks, prior §4; the separation group). It acts on every row a commanded aircraft draws after its
first predicted step, unless the aircraft is silent. Each candidate row (heading, altitude, speed) is predicted
$H = 96$ s ahead (`HORIZON_S`, a constant) from the present state, sampled every Δ. The commanded aircraft turns toward
the word's track at the motion's largest turn rate at its present ground speed (at most $g\tan\mu_{\max}/V$ where the
motion has a bank limit), moves toward the word's speed at the motion's speed change rate (a speed
word is its own target, "unchanged" the word in force; before its first word, the middle of the speed gate's
window of the flown type at the aircraft's mass, as a true airspeed at its present height, `Loop.approach_window`), and
climbs or descends toward a level class's level; under an angle class the prediction has no height yet (an open item
of stage C: it is to follow the angle law along the horizon), so the mask does not act on angle words. Each other aircraft holds its track
and vertical speed, moves toward its speed target (a commanded aircraft its word in force, before its first word the
middle of its window, in a go-around too, as the executor flies it; a recorded aircraft the middle of its type's
window at its maximum landing mass; none — its present speed held — for a type with no published approach speed or a
recorded aircraft in a go-around), keeps its runway and G, and leaves the scene once it crosses its threshold. Only the present state is read: no record's future, no aircraft that joins later, no other
commanded aircraft's words of the same row. Each predicted time is judged by the judge's single-pair rule
(`traffic_scene.separation.pair_rule`), with "established" recomputed from the predicted position and track
(`vocabulary.established.established_at`) and the wake minimum at a leader's threshold crossing. A loss counts only when
the aircraft answers for it: it is responsible, or (stage D) the partner is a recorded aircraft and either one is
responsible; the stage D exception for a loss in both records is not read. A pair with another commanded aircraft
counts only where both are established (D319: then the rules make the one behind responsible); a pair with a recorded
aircraft counts in every phase. An aircraft in a go-around answers for every pair, with a commanded partner as with a
recorded one, in every phase and also where only the partner is responsible (D321, the user 2026-11-18).

The three groups of columns, heading, vertical (altitude) and speed, are restricted in an order: heading,
vertical, speed; for an aircraft established on its final at the start of the row and not in a go-around: speed,
vertical, heading (in trail on one final the heights do not count, and heading first would push the follower off the
final). Tier $k$ frees the first $k$ groups of the order to avoid the loss and holds the others "unchanged"; the heading
column, drawn first, is free in every tier. A heading word is permitted when some row under the tier's freedom is not
lost; the tier is the first one that leaves a heading word. The later columns are masked after the words drawn before
them, under the same freedom. "Some row" is sought only among the words the other masks and the grammar permit, so every
permitted word has a lawful completion that is not lost, and no column is left empty. When no tier leaves a heading
word, nothing is masked. Each window result counts the rows by tier (`WindowResult.separation_tier_rows`, in the order of
`TIERS`, the rows with no tier last); `speed_mask_rows` counts the rows where the mask acted. Stated approximations: a
constant turn rate from the start of the turn, constant rates of speed change, the other
aircraft on straight lines.

On the final (D311, D317; JO 7110.65BB 5-7-1 b4, 4-8-1 b2, 3-8-1). A *conflict*: the aircraft is established on the
final of its runway at the start of the row, out of a go-around, and the row with every word "unchanged" loses a
separation it answers for. Inside the cutoff (the FAF or 5 NM from the threshold, the closer one), a conflict makes the
go-around due: the runway column permits only "go-around" (no sidestep to another runway). Outside it, the aircraft
holds its runway, heading and height: the runway column permits only "unchanged" and "go-around", the heading and
altitude columns only "unchanged", and the speed column the speeds that keep the row from being lost (tier
"speed"); when no speed does, the go-around is due as inside the cutoff. A due go-around that "go-around" is not
permitted for leaves the row unmasked; the rows are counted (`WindowResult.final_go_around_rows`: forced, not
permitted). From the row that says "go-around" the heading, the vertical and the speed are free again (order heading
first).

The speed floor (D320, the user 2026-11-18). A commanded aircraft is never given a speed word below the lower edge of
its type's approach-speed window (the lower flap configuration's published approach speed at the maximum landing
weight, scaled by $\sqrt{m / m_{\mathrm{MLW}}}$, as the true airspeed at its present height; the executor's own lower
edge), nor one within 1 m/s above it (the margin, 2026-12-01). "Unchanged" is never masked; a type without a published approach speed has no floor. Below the
window the executor would fly down to the stall speed, and a climb then stalls.

**Reward.** The landing term of an aircraft is $r_{\mathrm{land}} = 0.9^{\xi}$ if it lands and is responsible for no loss
of separation, else 0; $\xi \le 2$ is its number of go-arounds (a third is masked) (`post/reward.py`). With several
commanded aircraft, aircraft $a$'s credited reward adds the landing terms of its conflict partners $\mathcal P_a$ — the
commanded aircraft that lost separation with it in any run of the window, whichever was responsible:
$\tilde r_a = r_{\mathrm{land},a} + \sum_{p \in \mathcal P_a} r_{\mathrm{land},p}$ (`multi/credit.py`).

**Group advantage** (`post/branches.py`, `campaign/round_pass.py`). The $M$ runs of a window form a group; each commanded
aircraft has its own advantage.

- If the credited rewards differ: $\hat A_j = (\tilde r_a^{(j)} - \bar{\tilde r}_a)/\sigma_a$ (population standard
  deviation).
- If they are tied above 0 (second phase only; the capacity term may be set in the first phase too, see below): $\lambda_{\mathrm{smooth}}(r_{\mathrm{smooth}} - \bar r_{\mathrm{smooth}})
  + \lambda_{\mathrm{cap}}(r_{\mathrm{cap}} - \bar r_{\mathrm{cap}})$. The smooth term is minus the number of reversals
  of the heading instructions (`post/turns.py`; whether the altitude's reversals count is stage C's to decide). The capacity term, given only where the aircraft landed in
  every run, is $-\max(0, \min(t - t_{\mathrm{lead}} - (1+k)g,\ c\,g))$, with $t_{\mathrm{lead}}$ the landing of the
  leader on the same or a close parallel runway and $g$ the minimum landing interval at the follower's threshold speed
  (`multi/spacing.py`); the threshold stagger of a parallel runway is taken out of $t$.
- The margin shortfall (both phases, a setting not in the thesis, 0 by default; see below), in a tied group whose
  aircraft landed in every run or lost separation in every run: $-\lambda_{\mathrm m}(s_j - \bar s)$, added to the
  terms above where they apply.
- Otherwise the group gives no sample.

**The margin shortfall** $s$ (`campaign/window_loop.py` `step_shortfall`, `post/branches.py` `shortfall_advantages`). The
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
outcomes. In a group lost in every run it counts the time of the loss. (The thesis's later-loss term
$\lambda_{\mathrm{surv}}(t_{\mathrm{loss}} - \bar t_{\mathrm{loss}})$ for a group lost in every run was replaced by
this term, at weight 0 from D303 on, and deleted by the user 2026-11-24; the setting `late_weight` keeps 0, a record
with another value is refused.)

**The margin shortfall row by row** (D325, the user 2026-11-26; first phase only; setting `shortfall_credit`, `tied`
by default = the term above, `rows`; `post/branches.py` `row_shortfall`). Each step's charge $c$ is kept on the
aircraft's own row whose words were flown into that step (`WindowResult.shortfall_rows`, the row before the one flown
to; summed, $s$). In every group — rewards differing or not, every end — sentence $j$ gets on its row $r$ (from the
first predicted step) $-\lambda_{\mathrm m}\,(G^{(j)}_r - \bar G_r)$, with $G^{(j)}_r = \sum_{q \ge r} c^{(j)}_q$ its
shortfall from that row on and $\bar G_r$ the mean over the group's sentences that still have row $r$ (a row alone
gives nothing), added to the row's outcome advantage. The charge of a loss (the whole band to the record's end) is
kept, so it falls on every row before the loss. It never reorders outcomes: on each row, in increasing order of reward,
a sentence's $G_r$ is cut to at most $\min_{e:\,r_e < r_j} G^{(e)}_r + (r_j - r_e)/\lambda_{\mathrm m}$ over the
lower-reward sentences that have the row (each already cut), so that row's advantage is at least theirs; the cuts are
recorded. Only with $k_{\mathrm m} > 0$ and the group weight `equal` (the outcome not divided by $\sigma_a$; the user
2026-11-26), never with points' values. $\lambda_{\mathrm m} = \rho\,S^{\mathrm{rows}}_{\mathrm{out}}/S^{\mathrm{rows}}$,
$\rho = 1/2$, measured over the same rows (every sentence's rows from the first predicted step that another sentence
still has): $S^{\mathrm{rows}} = \sum |G_r - \bar G_r|$ before any cut, $S^{\mathrm{rows}}_{\mathrm{out}}$ the rows'
$|\hat A_j|$ of the differing groups. Each batch record holds `shortfall_rows` (`groups`, `rows`, `deviation`,
`outcome_push`, `cut_rows`, `cut_groups`, `cut_sum`); the groups file holds every group with an advantage on some row;
the rollouts hold each run's `shortfall_rows`. First campaign: $k_{\mathrm m} = 1$ (the band to twice the minimum).

The tied terms are not divided by a spread, so they never outweigh a difference of outcome. Their weights $\lambda$ are
set so that each tied term gives a share $\rho$ of the advantage of the differing groups in one round of the phase's start
model, $\lambda = \rho \cdot S_{\mathrm{out}} / S$: $\rho = 1/4$ for each of the second phase's terms, and
$\rho = 1/2$ for the first phase's margin shortfall, its only tied term (the user, 2026-11-23). The round records the
sums for this (`reversal_deviation`, `waste_deviation`, `shortfall_deviation`, `outcome_push`; the first
phase records the shortfall's with a band $k_{\mathrm m} > 0$, the waste's with $\lambda_{\mathrm{cap}} > 0$), and the
weights are settings.

**The record of the tied terms** (the user, 2026-11-24; `post/branches.py` `tied_record`, both phases, at every
weight). Each batch record (summed key by key in the round's `speaking`) holds `tied_terms`: for each term (`reversals`,
`waste`, `shortfall`) and each kind of group (`differ`: rewards differ; `tied_above_0`; `lost_every_run`: tied, lost
separation in every run; `tied_other`), `<term>/<kind>/groups`, `/sentences`, `/sum` (the term's level) and
`/deviation` ($\sum_j |v_j - \bar v|$, what a weight's measure reads); a group is counted where every run holds the
term (the shortfall only with $k_{\mathrm m} > 0$, the waste where every run landed). The round's rollouts
(`rollouts_<k>.pt`) hold each run's `reversals`, `waste_s` and `shortfall`. The select readout's margin shortfalls go
to `round.json` `shortfall_readout`, apart from the readout (by airport and over all, by outcome; empty without a
band); the select readout flies with the campaign's band, which changes no end. The first phase's settings of the two terms it can take have the second phase's names
(`shortfall_margin`, `shortfall_weight`, `waste_weight`, `waste_margin`, `waste_reference`, `waste_cap`; added
2026-11-23, 0 and the record reference by default).

Every instruction that run $j$ issued from the aircraft's first predicted step to its end (or its loss of separation)
takes $\hat A_j$. A window whose commanded aircraft failed in all $M$ runs gets `failed_extra_draws` more runs.

**Failed windows flown again** (second phase only, a setting not in the thesis, 0 by default; `campaign/multi_replay.py`).
With `replay_windows` $N > 0$, round $r > 0$ flies, after its own windows, at most $N$ windows of round $r-1$'s own draw
in which a commanded aircraft did not land in one or more runs (the round record's `speaking.unlanded`). They are chosen
with numbers of the replay's own, rebuilt from their stored records (`traffic_windows.fixed_sets.rebuilt` on the split as the draw chose, `multi_replay.DrawnWindows`) and appended, so the own
draw and its numbers do not change; a window is flown again once only, with the round's model and new run numbers. The
draw's record holds the count (`replayed`).

**Loss** (`post/loss.py`). Over the counted steps $\mathcal C$ of an update, each drawn term $q$ separately: the four
classes, the three "said" and the three positions (`prior.md` §4, a drawn row's probability):

$$
\mathcal L = -\frac{1}{|\mathcal C|}\sum_{(j,i)\in\mathcal C}\sum_{q}
  \mathrm{clip}_{\mathrm{dual}}\Big(\min\big(\rho_{j,i}^q \hat A_j,\ \mathrm{clip}(\rho_{j,i}^q, 1-\varepsilon, 1+\varepsilon)\hat A_j\big)\Big)
  + \beta\,\frac{1}{|\mathcal C|}\sum_{(j,i)\in\mathcal C}\sum_{q}\min\big(e^{\delta_{j,i}^q} - \delta_{j,i}^q - 1,\ 10\big)
  + w_{\mathrm{data}}\,\mathcal L_{\mathrm{pre}}
$$

- $\rho_{j,i}^q$ is the ratio to the model frozen at the start of the round's training pass (`PassStart`), each value's
  probability recomputed under the records it was drawn under (`train.masked_log_probability`), with dropout off. A
  term where nothing was drawn (a "said" that was not free, a position not drawn) has ratio 1 and adds no gradient.
- Each pass records the classes, the "said" and the positions apart (`loss.drawn_record`): the terms drawn, the share
  clipped, the largest ratio and the pull a term; and of each position column the entropy estimate (the mean log
  density of the positions drawn, the sign changed) and the log density's 10/50/90 % quantiles and largest value. A
  continuous mixture under a binary reward may sharpen without bound: these are read before an entropy term or a shape
  bound is added.
- The dual clip bounds the loss of a negative advantage at $3\hat A_j$ (second phase).
- $\delta_{j,i}^q = \log\pi_{\mathrm{base}} - \log\pi_\Theta$ (the KL estimate to the base model). Each term's pull
  is at most 10 (`PULL_CAP`; the user 2026-12-09, as verl's `low_var_kl`): a term above it adds 10 and no gradient. A
  position term can be far above it (about $e^{37}$ once in 96 rounds, which made the update's gradient norm infinite).
  Each pass records the share of each kind's terms at the cap.
- $w_{\mathrm{data}}$ adds the pre-training loss on sequences of the training days (0 in the formal runs).
- An update holds several groups; it is computed in memory pieces, each piece's loss divided by the counted steps of the
  whole update, so the summed gradient is the update's. A piece holds whole windows and is cut to its own longest
  sequence (a step reads only the steps before it). Pieces are `windows_per_piece` windows each, or with `piece_gib`
  packed longest window first within that many GiB of estimated GPU memory, $c_0 + c_1 BR + c_2 BR^2$ ($B$ sequences,
  $R$ steps), the coefficients fitted once in the campaign's profile (`multi_profile`). The test MC9
  (`tests/test_multi_joint.py`) holds the gradient the same under every cut; no run checks it.

**The hard windows of phase 1** (settings of stage C, all off by default).

- *The hard list* (`campaign/hard_list.py`, runner `hard_windows`): the train flights whose real window a model lands in
  at most 2 of 8 runs. A round draws `hard_per_kind` windows from the list beside its `per_kind` windows
  (`round_draw.draw_with_hard`): each kind (real, A, D, B) is made anew each round, and no kind of a flight is drawn
  twice in a round. The airports are drawn as the list holds them, not evenly (an agreed exception), so a readout is
  reported by airport. `campaign.json` records the list's path and sha256.
- *The added runs*: a window landed in at most `failed_extra_landed` of its $M$ runs gets `failed_extra_draws` more
  runs in its group.
- *The KL reference* (`kl_reference`): the base model, or the start of the campaign. The start stays the same in every
  round.
- *The pull of the easy windows* (`kl_easy_weight`, `kl_easy_landed`; `post/branches.py` `EasyWindows`): a window
  landed in at least `kl_easy_landed` (7) of its $M$ runs is easy. Its steps take $\beta_{\mathrm{easy}}$ in place of
  $\beta$ in the KL term, over the same divisor $|\mathcal C|$. An easy window whose runs have no advantage at all (each
  landed, no margin shortfall) is then trained on too, at $\hat A = 0$: the pull alone. So the hard windows can move the
  model while its words on the easy ones stay near the reference. These added windows also give more updates and a
  larger divisor, so the control of a test of $\beta_{\mathrm{easy}}$ is a run at $\beta_{\mathrm{easy}} = \beta$. The pass records the easy windows' steps
  (`easy_rows`) and their pull a step before its weight (`kl_easy`). The added runs do not count.
- *The taught pass* (`campaign/taught_pass.py`, `teach_lr`): after the GRPO pass, the landed sentences of the windows
  given added runs are teacher-forced. The loss is $-\log\pi_\Theta$ of the class terms and the "said" terms, plus
  $\beta$ times the KL pull of every term; the positions (continuous) are not taught. Each window has the same weight:
  the mean over its sentences of the mean over their steps. The optimizer is a new AdamW each round at `teach_lr`.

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
| Masks (the speed mask `crossing`, deleted 2026-11-20; the records now read as the groups) | rules 1–3 (the procedure masks of then); no go-around rules, no separation mask | the same |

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
| The open-loop and closed-loop reading | `data_pipe/labeller/read.py`, `data_pipe/labeller/vertical.py`, `data_pipe/labeller/decoy.py`, `autopilot/closed_loop.py`, `simulation/executor/corrector.py` |
| The day split | `data_pipe/scenes/day_split.py` |
| Pre-training (loss, schedule, range test) | `prior/train.py`, `experiments/prior_holdout.py` |
| The windows and their kinds | `traffic_windows/scene.py`, `traffic_windows/kinds.py`, `traffic_windows/multi.py` |
| The separation judge and responsibility | `simulation/traffic_scene/separation.py`, `traffic_windows/answering.py` |
| The landing term, credit, capacity, reversals | `post/reward.py`, `multi/credit.py`, `multi/spacing.py`, `post/turns.py` |
| The hard list; the taught pass | `campaign/hard_list.py`, `campaign/taught_pass.py`, `post/loss.py` (`taught_step`) |
| The pull of the easy windows | `post/branches.py` (`EasyWindows`), `post/loss.py` (`update_step`) |
| Groups and advantages | `post/branches.py`, `campaign/round_pass.py` |
| The margin shortfall: each pair's margin, the count in the loop, the tied term | `simulation/traffic_scene/separation.py` (`step_judged`), `traffic_windows/judge.py`, `campaign/window_loop.py` (`step_shortfall`), `post/branches.py` (`shortfall_advantages`) |
| Failed windows flown again | `campaign/multi_replay.py`, `campaign/grpo_round.py` (`SampledRound.unlanded`) |
| The mask contracts; the speed masks; the speed targets | `simulation/vocabulary/masks/contracts.py` (`MaskContract`), `simulation/vocabulary/masks/speed.py` (`speed_floor_checks`, `speed_ceiling_checks`, `speed_target_part`), `campaign/speaking_loop.py` (`_speed_floor`, `_speed_ceiling`), `campaign/window_loop.py` (`_targets`), `simulation/executor/speed.py` (`ApproachWindow`) |
| The separation mask: the prediction, the tiers, the column masks | `simulation/vocabulary/masks/separation.py` (`Context` :165, `predict_partners` :406, `RowCheck` :456, `column_masks` :555), `simulation/vocabulary/cpp/src/separation/`, `campaign/window_loop.py` (`_targets` :500, `_separation_columns` :608, `_row_check` :672), `traffic_scene/separation.py` (`pair_rule`), `vocabulary/established.py` (`established_at`) |
| The loss (clip, KL, data term, pieces) | `post/loss.py` |
| A round; the campaigns | `campaign/grpo_round.py`, `campaign/round_loop.py`, `campaign/multi_round.py` |
| The settings and their defaults | `campaign/round_settings.py`, `campaign/multi_settings.py` |
