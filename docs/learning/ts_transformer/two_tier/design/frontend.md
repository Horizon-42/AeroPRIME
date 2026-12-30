# Two-tier model: the Training view

**Summary.** The Training view is the page of the frontend (`aeroviz-4d`) where the user sees what each stage of the
two-tier model does: the words, the sentences that the labeller reads and that the models say, the tracks that the
executor flies, and the results of the experiment that made each set. The four stages (A, B, C, D) share one layout,
built from shared parts; stages C and D share one window view. This document gives the rules of the view, the layout,
each stage's view, the shared controls, the backend's routes that serve the view, and the content of the Training sets.

**Language.** This document uses the writing rules of ASD-STE100 (Simplified Technical English): short sentences, active
voice, one meaning for each word, and technical names that the terms define. The words were not checked one by one
against the STE dictionary. Units are SI only (m, m/s, deg, s). The thesis's terms and symbols, and the code's name
for each, are in outline §7; this document uses the code's names, which are also the names that the view shows
("word", "row", "sentence": the value of a primitive, the instruction step, the instruction sequence).

**Scope of this document.** This document gives the current design of the Training view: its decisions, its rules, its
parts and its formats. The code is on the branch `two-tier2`. The milestones done (F0–F5 and the layout's build),
their specifications, commits and checks, and the text that a later decision replaced are in the log,
`docs/learning/ts_transformer/two_tier/logs/frontend_log.md` ("the log"), and in fronter's log
(`readouts/2026-10-06_fronter_implementation_log.md`). Paths in backticks are relative to `learning/ts_transformer/`
unless they start with `apps/frontend/`, `apps/aeroviz_backend/`, `4dTrajectory/` or name the repository root; frontend paths
without a prefix are under `apps/frontend/src/`; `readouts/` is `docs/learning/ts_transformer/two_tier/readouts/`. This document holds what was
outline §6 until 2026-10-06 (the user): outline §6.1 is §2 here, outline §6.2 is §3 with the same item numbers, and
D133–D136 are this document's.

---

## 0 Status

### 0.1 Decisions

The decision numbers are shared by all documents (outline §3). Each row gives the rule in force and, after "Why", its
reason. The history behind a row is in the log (§L1).

| # | Decision | Source |
|---|---|---|
| D109 | The Training view opens the set of the base model's one validation readout (§2 item 4, prior B6) as it opens the others, and a click on a word flies its segment live: the backend rebuilds the val flight and flies the words that the readout already flew (the same states within the executor's bound), so it gives no new reading of the val days. Only that set: the frontend's reader and the backend's live segment take the splits a set may hold from its caller (stage A's own sets: train and select; stage B's sets: also val, for a set exported from the claimed validation readout, prior B10). Why: A23's reader and live segment accepted train and select only, so the planned publication did not open (the log, §L1) | User, 2026-10-05 |
| D133 | The Training views of stages A, B and C share one layout (§3). The user decided: one layout with the switch between the stages kept; a set's intent read from `docs/learning/ts_transformer/experiments/intents.json` through the backend, with no export, set or index format changed. Claude's design of the parts, on stage B's request: the left panel holds the set chooser with the set's own line of the intent registry, the item list with the same four columns, one-line readouts and the Draw switches, and no table; the sentence bar's tabs choose the sentence on screen in every stage (B: Labelled, Closed loop and the samples; C: Labelled and the rounds), and the bar's chips and notes follow the kind of that sentence; the details page in every stage, its first section the set and the experiment; what follows the cursor (B's probability of "go-around" at the cursor) stays in the left panel, since the details page is modal; shared parts, not copies. Why: B's and C's views chose the sentence in a table of the left panel, so that the bar's tab "Δ 4 s" meant the table's choice; B's details page was disabled and C's ⓘ opened nothing; no view showed a set's intent | User, 2026-10-06 (the layout, the intent's source, the order); the parts: Claude, on stage B's request |
| D134 | The Training view's details page holds the results of the experiment that made the set (§3 items 3, 4): stage A — the labelling (train and select only), the executor's closed-loop replay at each Δ, the set's flown flights, the vocabulary; B — the free generation the set was made from, the training, the validation (the base's val set only), the choice; C — the rounds, the checks at the campaign's start, the window. The first section is the set and the experiment, with one line of provenance; "What this view shows" and the row inspector are removed. The backend reads the results (`GET /training/results`) from the files the set names under `4dTrajectory/outputs/` and answers named fields only; no answer holds a reading that the design keeps unshown (stage A's val block, the val counts of a run's identity), and B's validation only for the set of the claimed readout. It replaced the sections of D133; its own sections are replaced by the models' statistics (D159), and the route stays. Why: the user found D133's page wrong: its sections (the intent and a list of paths, usage notes, the set's own 20 sentences counted, a row inspector that repeats the bar) were Claude's reading of the page before A23 as a place for long text; that page held the experiment's results | User, 2026-10-06 (the results, read through the backend, the removals); the sections and the route: stage B's proposal, with Claude's guards of the val days |
| D135 | Every sentence on screen is drawn with the envelopes of its words (§3 items 6, 7), simpler than the instruction-v3 view: lateral, each heading word's judged rows on the ground with the rows outside its band in red; vertical, each altitude word's tube as a wall with its two edges; the speed bands in the charts only; no capture turn or corridor, and only the envelopes of the sentence on screen. The export computes them: one function of stage A's Training export (`flown_sentence`) gives the block of every flown sentence in every stage (the outcome, the crossing, the track unrounded, the attitude, the envelopes), and one writer of the Training files serves the three stages. The sample formats got new names (§7). The trained base is not affected: B's export opens it read-only and writes only under `apps/frontend/public/data`, the base's directory is read-only with its `SHA256SUMS`, and stage C opens the base itself and reads no Training set. Why: B's and C's exports wrote no envelopes, so their sentences were drawn without them, and three copies built the block of a flown sentence | User, 2026-10-06 |
| D136 | The Training view shows how fast the model speaks (§3 item 10): a runner (`model_speed`) measures, on select-day flights or windows and never on val or test, the time of the prior's step of a row and of the executor's steps of it, apart, on the CPU (one thread) and the GPU, for one aircraft at a time and for a batch of 400, with p50, p95 and the largest time of a row, the rows per second and the share of Δ = 4 s; stage B's base and stage C's chosen round, each on a seeded sample of its flights or windows; no Training set names the readout (D178 (7)); the details page no longer shows it (D159: the user, 2026-10-07, removed the speed with the other readings from the page), and the readout stays in `4dTrajectory/outputs/POOLED/speed/`. Why: the view showed only the executor's computing time of a live segment; no readout recorded the prior's time to say a row, and only C8's profile timed the prior's step, for one batch of windows | User, 2026-10-06 (the speed in the view); the measurement and its settings: Claude's proposal |
| D154 | **The Training view has its own design document and its own implementer.** This document holds the rules and the layout of the Training view of every stage (was outline §6), the view of each stage (§4, §5) and the shared controls (§6). Fronter, an implementer of its own, builds and keeps the Training view: the frontend's Training page, the backend's Training routes and live segments, and the Training exports of every stage with their formats (§8). The stages' implementers build the data that the exports read; an export reads its stage only through that stage's public interface (vocabulary §6 item 8, prior §7 item 8, post-training §9 item 13, multi-aircraft control §10). Why: each stage's view was built by that stage's implementer, so parts were copied before they were shared (D133), and a fourth stage brings a fourth view | User, 2026-10-06 |
| D155 | **The cursor is one slider, the same in every stage** (§6.1). Under the readouts of the left panel, a slider moves the one cursor of the view over the rows of the sentence on screen: by drag, by a click on its track, or by keys. Its track carries each stage's own marks: B, the probability of "go-around" along the sentence; A, the rows of correction words; C and D, the losses of separation and, in D, the aircraft's silence; every stage, the first predicted step. No stage draws a strip of its own; the sentence bar's steps and bands and the read-back charts still move the cursor. Why: the user (2026-10-06): moving the aircraft along its track from the left panel is good, but it should be a slider, and one control for stages A, B, C and D | User, 2026-10-06 (a slider common to every stage); its form: Claude |
| D156 | **Stage D's view is stage C's window view with several commanded aircraft** (§5). One window view serves stages C and D: a window holds a list of commanded aircraft (stage C's hold one), one of them selected. The sentence bar shows the selected aircraft's sentence with stage C's tabs; one line of the left panel, the aircraft strip, shows each commanded aircraft's outcome in the round on screen and selects one; the scene draws every commanded aircraft, the selected one with its envelopes. Stage D is a fourth entry of the stage switch with its own index; the window sample gets one new format for stages C and D. D's view adds no colour and no second chooser. Why: the user: one view if stage C's view can take stage D with a small change, a view of its own only if the change is large. Claude's count of stage C's window view showed a small change against a copy (the log, §L1) | User, 2026-10-06 (one view when the change is small); the count and the design: Claude |
| D159 | **Three corrections of the view after the instruction-v3 view, with the least code** (the user, 2026-10-07; the reference is the instruction-v3 view's design, `docs/apps/frontend/36-2026-09-20-training-module.zh.md` §3.1, §4.4, §4.8, §4.9, §4.11, never its code). (1) **The details page is the models' statistics** (§3 item 3): two sections, "The set and the experiment" and "The models' statistics", a table with a row for each sentence kind of the set and its shares (landed, go-around, timed out; in a window, the losses of separation and the mean reward), on the set's own sentences and on the formal readout; every other section of D134 (the labelling counts, the losses of each epoch, the choice, the speed, the checks) leaves the page and stays in the stage's readouts. (2) **A line on the ground never reads as a track in the air** (§3 item 6): every line on the ground is dashed, thinner and fainter; the tracks in the air stay solid. (3) **Each kind of sentence has its colour** (§3 item 11): the observed track near-white, the labelled sentence flown by the executor teal, the base magenta, a post-trained round yellow-green, stage D's model raspberry, from the instruction-v3 view's validated palette. The backend and every format stay as they are: the page reads the counts that the results route already answers. Why: the user found the page a list of readings that say nothing of the models, the ground lines confused with the tracks, and every flown sentence in one colour; the instruction-v3 view had solved the three, and A23 removed its code with instruction-v3's formats without carrying its design | User, 2026-10-07 (the three corrections, the page without the other sections, the least code); the form: Claude, from the instruction-v3 view |
| D160 | **Fronter's readings of F0–F2, accepted** (`requests_from_fronter_to_designer.md`, 2026-10-07): (1) the slider's track is the sentence bar's axis (`readingAxisEndS`, one definition), its stops the observed 2 s rows before the sentence opens and then the sentence's own rows, ← and → one stop; (2) stage A's labelled tab has no first-step tick (the first predicted step differs by Δ), a Δ tab has that Δ's; (3) in a window the Labelled tab and its round keep the flight and the cursor, clamped to the new axis; (4) the window segment's request requires `aircraft`, its answer the window segment's format (§7), an old page or answer refused by name; (5) the window sample's fields as built (§5.7); (6) one set kind `training-windows` and one index format for stages C and D (§7); (7) an aircraft that answers a loss ended `lost_separation` or is silent from a row on (D144), checked again against stage D's MC0 at F3; (8) window times from row 0, each aircraft's flight time through its `clockS`; (9) the statistics' rows: stage A one row for each Δ of the set, B the closed loop at the prior's Δ and the prior's samples (magenta), C the start (the base, magenta) and each round; the labelled sentence has no row; (10) the formal readout of a row: A the executor's replays of the set's splits at that Δ at the set's airport, both dynamics groups; B `source.readout` at the set's airport, every side and stratum (the user's decision, so that the two columns count the same flights); C each round's selection readout at the set's airport; B's closed loop and C's start "—"; (11) the go-around column is the go-arounds said per sentence (a sum over the sentences, as the readouts count it), headed "go-arounds / sentence", not a share; timed out is the judge's `timeout`; stage A has no go-around count; a missing section's reason above the table; (12) a campaign's start is the base (magenta); a tab has its kind's square swatch beside its outcome's round dot; the aircraft model on a flown sentence is tinted in its kind's colour; the outcome's dot is green for landed (its value: §3 item 11, D177) and red otherwise, so that teal means only the closed loop | User, 2026-10-07 (all twelve; (11) and (12) changed as proposed by Claude) |
| D177 | **Fronter's readings of F3, F4 and the start's colour, accepted; the landed green** (`requests_from_fronter_to_designer.md`, 2026-10-08; the numbers are that note's). (1) The landed outcome's green becomes a green at an OKLab ΔE of at least 11.9 from the post-trained yellow-green on the bar's surface (the palette's floor), chosen by fronter, one constant (§3 item 11). (2) A start from another campaign's round (post-training D162), and stage C's round as stage D's start (multi-aircraft control D164), has the post-trained colour. (3) The window segment's request names the stage, C or D (set ids are not unique across the two indexes); the answer is the window segment's format (§7). (4) Stage D's Training files (`MULTI_FILES`) live in `post/training_files.py` beside stage C's. (5) "This round" counts a round's losses, a pair at one step once; the details page counts the windows with a loss of each kind, once a kind a window (the readout's `loss_windows`), beside the readout's four pairs; the readout counts a landed commanded aircraft as recorded, so the two counts can differ. (6) Stage D's start has no formal readout on stage D's windows: its row shows "—" and the results route says why. (7) A commanded aircraft is drawn in 3D from the row it joins; a loss is drawn at its time between any two aircraft, also one in a commanded aircraft's observed rows (stage C's view too). (8) The bar's loss chip names the loss that the aircraft answers for, else "no loss it answers for"; the slider marks every loss it is in. (9) Stage C's export flies a window of several commanded aircraft (F3's fixture) with stage C's loop and rule, a later member's numbers a mirror of stage D's (stage C's code imports none of stage D's). (10) Stage D's sets name no speed readout (D136 times stages B and C). (11) A loss is written once: an answered one at its step; every other loss holding a commanded aircraft once for each run of a pair's loss over successive steps, at its first step, dashed (multi-aircraft control D145). (12) Those other losses come from one generator of the census's step loop in `multi/census.py`, which the readout and the export both use (built; stage D's export calls it). (13) A silent aircraft that flew on is written to its own end, its reward 0 and its loss answered; the set's column counts it as lost separation, the strip and the list its written outcome. (14) Stage D's drawn sets take the campaign's readout windows (real, every span), each aircraft flown with the readout numbers of the set's seed and its place in the set, as stage C's drawn sets (a listed set: post-training D176). (15) The steps at which a recorded aircraft reads a faulty point come from a public reader of the window loop (post-training §9 item 8, `WindowLoop.fault_readings`; stage D's export calls it) | User, 2026-10-08 (all; (1) on Claude's proposal) |
| D178 | **Fronter's readings of F5 and the speed readout, accepted** (`requests_from_fronter_to_designer.md`, 2026-10-08; the numbers are that note's). (1) `--windows` reads the list file that `window_list` writes (`list.json`); a set records its path and sha256. (2) A listed set's airports are the list's: `--airports` is refused with `--windows`, and an airport without a listed window gets no set. (3) `--per-airport`, `--seed` and `--kinds` have no argument default, so that one given with `--windows` is refused; a drawn set without them takes 10, 1337 and `real` (`DRAWN_PER_AIRPORT`, `DRAWN_SEED`). (4) A listed cohort: `form` `listed`, `split`, `list`, `sha256`, `chose` (the list's sentence), `listCount`, `windows` (this airport's), `selectSeed`; a drawn cohort is v4's fields with `form` `drawn`; the index entry's title says "listed windows"; the details page gives one line for each form. (5) The landed green is `#16a34a` (OKLab ΔE 23.5 from the post-trained yellow-green, 12.2 from the closed loop's teal), one constant with the DA check's "passed" (`TRAINING_DECISION_PASS_COLOR`). (6) Two copies go: stage C's `identity_of(stage, window)` in `post/window_lists.py` (built; the export calls it), and one helper of stage D for the positions that `multi.census.judged_steps` reads (not built: stage D's export keeps its mirror of `multi_readout.window_losses_of`'s positions, pinned by a test). (7) **The speed readout is unbound from the Training sets** (the user, 2026-10-08: "解绑，B 和 C 都改"): no set names a speed readout, the exports of stages B, C and D take no `--speed` and write no `source.speed`, the results route reads none; `model_speed` writes its own `speed.json` (§3 item 10). **The formats keep their names** (the user's explicit exception, 2026-10-08): the sets of B and C published before the change hold a `source.speed` that no reader reads, and later sets do not have it; no reader branches on it, and renaming would export every published set again, the base's val set included. (8) `model_speed` times a sample (the user: "sample 一部分就可以"): stage C speaks a seeded draw of its selection windows, `--per-airport` an airport (default 20, as stage B's), each at its place with its readout's numbers; a batched setting draws at least its batch, an equal share an airport; `speed.json` records the draw. `model_speed` is fronter's runner (§3 item 10) | User, 2026-10-08 ((7) and (8) the user's; (7)'s exception and the rest on fronter's readings) |
| D238 | **The probability of each word a model says is kept and drawn** (§3 item 12). (1) The speaking loop keeps, for each row said to a flight, the probability of each column's word in the distribution it was drawn from (`Speaker.drawn_probability`: the masks and the temperature applied; "unchanged" too; NaN in a given row): `SpeakingLoop.word_probability`, `Generated.word_probability`, `WindowResult.word_probability`. (2) A free-generation readout stores it (`ts-prior-free-generation-v5`); the Training sets of stages B, C and D write it as `wordProbability` (`data_pipe/labeller/training_files.py` `word_probabilities`: four significant digits, a given row null; formats §7). (3) The sentence bar draws it (§3 item 12; the picture is D246's shading and D247's switch — the first picture, a gauge in the word's tick, was removed by D247); the number is in the band's and the step number's tooltip, and the bar's notes tell how to read it. A sentence that no model said (the labelled sentence, the closed-loop reading's) has no probability. Why: the user asked to see how sure the model was of each word it said, by a modular change of the generation and of the bar, with no other change of the view | User, 2026-10-19 |
| D245 | **A field that only the view draws may be absent from an older set** (§2 rule 2, §7). In a display file of the Training view (a Training sample or index, an answer of the backend's live segment) a NEW field that only the view draws may be absent in a file written before it: the reader reads its absence as not recorded, the view draws nothing for it, and the format keeps its name. Every other field stays required; a change of structure or meaning still takes a new format name. The first such field is `wordProbability` (D238): the prior sample stays `aeroviz-training-prior-sample-v6`, the window sample `aeroviz-training-window-sample-v7`, and a set exported before D238 shows its words with the plain tick. Why: a new name for a display field made every older set unreadable — stage B's `prior_b21_base_val_20261015` could be shown again only by a second val read; the user asked whether the version names were over-designed and agreed to this rule | User, 2026-10-24 |
| D246 | **A model's word band is shaded by its probability; the bar's header stays on one line; stage B opens its newest set** (§3 items 1, 2, 12). (1) The fill of a model's word band goes from opacity 0.04 at probability 0 to 0.45 at probability 1, in a straight line (`PROBABILITY_FILL_OPACITY`, `bandFillOpacity` in `TrainingSentenceBar.tsx`): never opaque, so the label and the rows under it stay readable; the yellow outline shows the selected word. A word that no model said keeps its fixed fills (0.16, a correction 0.3, selected 0.4). (2) While a word of a model's sentence is selected, the header has a chip with its column, its word and its probability ("heading −5° · p 0.048"), its full reading in its tooltip. (3) The header is one line: the tabs (at most 40 % of its width; they wrap among themselves), then the facts — the callsign, the chips and the live executor's line — in one region that takes the width left and is cut at its end with a fade (each fact's full reading is its tooltip), then the controls (the cursor readout, Fly, Read-back, ⓘ) at their own width. A long fact can no longer move a control to a second line. (4) Stage B lists its sets newest first and opens the newest: the index lists the sets in the order they were written (an export only appends, `TrainingFiles.write_set`), and every set written after D238 carries the probabilities. Why: the user asked to see the probability of the selected word in a chip, the probability of each word as its band's opacity (not up to 100 %, and good to look at), a header whose controls never go to a second line by construction, and a set with the probabilities opened first | User, 2026-10-24 |
| D247 | **The tick carries no probability; a switch "Words | p" chooses what the bands say** (§3 items 2, 12). (1) The tick at a band's left is again only the word being said, in every sentence (`WordTick`): the gauge of D238 is removed. (2) In the bar's header, after the facts, a switch of two halves, "Words" and "p" (`.training-sentence-label-switch`): with "p" each band says the probability the model said its word with (`bandText`, `formatProbability`; "—" for a row given to the model), with "Words" its word. The choice stays across flights, tabs and sets while the bar is shown; a sentence without probabilities (the labelled one, the closed-loop reading's, a set exported before D238) says its words, and the switch is disabled with its reason in its tooltip. The shading (D246) and the chip (D246) stay. Why: the user found the gauge unreadable ("根本没有任何可识辨性"), and the chip can be cut when the facts do not fit, so the user asked for a switch between the content and the probability | User, 2026-10-24 |
| D305 | **A Training export flies the stored closed-loop sentences with today's executor** (the user, 2026-11-12: "导出以现在的执行器为准"; written in vocabulary D305 on two-tier2 before the design rewrite). Executor D293 kept the closed-loop sentences of `instruction_language/v24_20261101`, which today's executor flies a few millimetres apart (1.7 and 8.6 mm at KRDU). Every Training export of stages A to D flies each closed-loop sentence it writes again and compares it with its stored states on every 2 s row and with its stored outcome: within `STORED_SENTENCE_BOUND_M` = 0.25 m (`campaign/training_sets.py`) and to the same outcome, the flight is written with the states flown again; farther or to another outcome, it is left out of the set (and so is a window of stage C or D that holds it as a commanded aircraft) and named in the set's cohort (`changedByExecutor`: the flight, the row interval, the largest distance, the two outcomes); a state that is not finite is refused. The live executor compares with the set's own exported track within the executor conformance's bound (`STATE_BOUND_M`, 1e-6 m) and to its outcome and end cycle, as for stages B to D (the user, 2026-11-14: the export alone judges the stored states; the live check compared with them within 0.25 m until then, as a horizontal distance where the export reads each axis, and refused a flight the export kept). The data, the models and the stored sentences are not changed. One export writes the sets of stages C and D (`experiments/campaign_training_export.py`, R95). |

### 0.2 Open items

None.

### 0.3 Implementation

The view of every stage is built (§3–§6): the layout (D133–D136), F0–F5, the start's name after post-training D162,
the evaluation's landing verdict (vocabulary D196) and the results route of a start from the base (multi-aircraft
control D200). Their commits and checks are in the log (§L2) and in fronter's log. Every part is in `two-tier2`.

| Stage | The published sets (each airport; formats of §7) |
|---|---|
| A | `closed_loop_v19_20261014` (artefact `v19_20261014` / executor `v24_20261014`, sample v13; 2026-10-24) |
| B | `prior_b21_base_val_20261015` (val, no word probabilities: exported before D238); `prior_b21_base_val2_20261024` (the second val read, the user 2026-10-24: the same words with their probabilities); B21's CV folds on their held-out airport's select days, with word probabilities (2026-10-24, the user: to compare them): `prior_b21_fold_C_<airport>_20261024` (configuration C, chosen), `prior_b21_fold_E_<airport>_20261024`, `prior_b21_fold_C_s2024_<airport>_20261024` (renamed 2026-10-25 with the configurations, prior §5) |
| C | `windows_seg60_r5_20261008`; the listed sets `loss_windows_seg60_20261008`, `loss_windows_c10_20261008` |
| D | `majority_formal_r7_drawn_20261012`, `majority_formal_r7_not_landed_20261012` |

### 0.4 Plan

No part is open. A change of the view or of the backend waits for the user's permission (outline §5 rule 11).

---

## 1 Scope

- **This document owns** the Training view of every stage: the frontend's Training page (`components/TrainingPanel.tsx`,
  `components/Training*.tsx`, `components/training/`, `data/training*.ts`, `hooks/useTraining*.ts`,
  `scene/trainingEntities.ts`, `utils/trainingWordColors.ts`), the backend's routes that serve it (`GET
  /training/results`, `GET /experiments/intent`, the live segments `apps/aeroviz_backend/autopilot_segment/`), what each
  stage's Training set holds and the names of its formats.
- **It reads** the outline; each stage's public interface for its Training export (vocabulary §6 item 8: `flown_sentence`
  and the one writer of the Training files; prior §7 item 8: the procedure block; post-training §9 item 13: the window
  sets) and the stage's decisions that the view shows (D109, D127, D129, multi-aircraft control D140–D152).
- **It gives** the user's view of every stage, and the check that a published set opens and flies (§2 item 6).

---

## 2 Rules

Each stage ends with a milestone that brings the view to that stage (the user, 2026-10-04): vocabulary A23, prior B6,
post-training C11; for stage D, fronter's F2–F4 (§8). The user sees each stage in the view before the next one builds
on it.

1. **What follows the stage.** The backend's live executor (`apps/aeroviz_backend/autopilot_segment/`, a click on a word
   flies its segment), the Training export of the stage's results, and the frontend's Training view (`aeroviz-4d`). The
   archived exports and display code (not in this repository: `data_pipe/labeller/training_files.py`,
   `instructions/display.py`, the `*_training_export.py` runners, `campaign/training_attitude.py`) come back,
   rewritten, in the stage that needs them.
2. **Formats.** Every changed export format gets a new schema name, and the frontend refuses an old one (outline principle 8).
   The one exception: a new field that only the view draws, absent in an older set, is read as not recorded (D245).
   The frontend reads the reading name and the format names, not the spec sha (D21). The fixtures of the frontend's
   tests are written by the export code, not by hand.
3. **Beside the old sets.** The worktree's `aeroviz-4d/public/data/airports` is a link to the live data (outline §5 rule 1).
   A stage's export writes its own index under a new name beside `training/index.json`; the old index and its sets
   stay unchanged, so the Training view of the main checkout keeps working until the user merges.
4. **Publication.** The intent of each published set is in `docs/learning/ts_transformer/experiments/intents.json`, committed before the
   export. Train and select flights; val flights only from a readout that a plan already makes (the base model's one
   validation readout, prior B5), never a new read of the val days. That set opens and flies live as the others do
   (D109).
5. **The user's view.** A test stack from the stage's worktree: the backend and vite on their own ports (outline §5 rule 13 for
   the memory). The report gives the address and the stop command (`kill $(lsof -t -iTCP:<port> -sTCP:LISTEN)`). The
   main checkout's services are not touched (outline §5 rule 8).
6. **The check.** A published set opens and plays in the browser, and a live segment equals the flown states of the
   export from the same state with the same words (the executor conformance tolerance). The browser check runs in a
   one-shot subagent that returns a short verdict; HTTP 200 is not "it loads".

## 3 One layout for every stage (D133–D136, D155)

Stages A, B, C and D keep their own sets, readers, sessions and live segments, and the switch between them at the top
of the left panel ("Sets of": stage A, B, C or D, offered where the airport has their sets). Their views share one
layout, built from shared parts; stages C and D share one window view (§5, D156). The items below were written for
stages A, B and C (D133); stage D's rows are added, and §5 gives the rest of its view.

Why: B's view (prior B6) and C's (post-training C11) were built on one template that chose the sentence in a table of
the left panel; the sentence bar's tabs then read "Labelled" and "Δ 4 s", and "Δ 4 s" meant the table's choice. B's ⓘ
was disabled, and C's ⓘ opened nothing, because only stage A's session draws the details page. No stage's view showed
the intent of its set, or the results of the experiment that made it. The sentences of B and C were drawn without the
envelopes of their words, because their exports wrote none (D135).

1. **The left panel**, top to bottom, the same in every stage:
   - the stage switch;
   - the set chooser: a choice of set (its id and its count of items), and under it one line: the set's own line of
     the intent registry (item 5) and a SMOKE tag for a set whose source says smoke (stages B and C; stage A's sets
     have no such flag). The line opens the details page on "The set and the experiment". Stage B lists its sets
     newest first and opens the newest (D246);
   - the list of items (flights; in stage C, windows), with four columns in every stage: the callsign; the runway
     (stage C: the recorded runway, post-training D129); the stratum (stage C: the window's kind); the outcomes of the
     item's own sentences, as the number landed of all (stage A: its closed-loop sentences, one for each Δ; B: the
     prior's samples; C: the rounds, and the count of other aircraft), with each sentence's outcome in the tooltip;
   - the readouts of the item, one line each: stage A — the flown flight at the tab's Δ (the outcome and its time, the
     evaluation's verdict, the DA check); B — this sentence (the outcome and its time, the evaluation's verdict, the DA
     check, the go-arounds) and, at the cursor, the
     probability of "go-around", whether the procedure permits one, on final or not and the count of words blocked in
     each masked column (the probability of "go-around" along the sentence is drawn on the track of the cursor slider);
     C — this round (the outcome, the reward, the loss of separation or none) and the window (its kind,
     its other aircraft by role). These lines follow the item and the cursor; they open no page;
   - the cursor slider (§6.1, D155), one line, for the sentence on screen, in every stage;
   - the Draw switches: the envelopes' first (item 6), then the stage's own.

   No table is in the left panel, and no block of more than one line.

2. **The sentence bar's tabs choose the sentence on screen**, in every stage. The left panel has no second chooser:
   one state of the app holds the choice, and the session gives the bar its tabs.

   | Stage | The tabs |
   |---|---|
   | A | Labelled · Δ 2 s · Δ 4 s · Δ 8 s (one for each Δ of the set) |
   | B | Labelled · Closed loop · 0 · 1 … (the prior's samples, by their number) |
   | C | Labelled · Start (base) · r1 · r2 … (the rounds) |
   | D | Labelled · Start · r1 · r2 … (the rounds, of the selected commanded aircraft, §5.3) |

   Labelled is the labeller's open-loop reading of the observed flight (stage C: of the recorded flight of the
   commanded aircraft; for a window of kind B, its tooltip says that the window starts from a moved start). B's Closed
   loop is stage A's closed-loop sentence of the flight at the prior's Δ. A tab of a sentence with an outcome carries a
   small dot in the outcome's colour (`trainingOutcomeColour`), and its tooltip gives the outcome, the time and the
   go-arounds. Many tabs wrap onto a second line (the bar measures its own height); the arrow keys move between the
   tabs, Home and End go to the first and the last. A tab chosen stays chosen on the next item of the same stage when
   that item has it; else the stage's first choice (A: the set's first Δ; B: the first sample; C: the last round). A
   word of the sentence on screen flies live: stage A's closed-loop sentences on stage A's segment, B's closed
   loop and samples on the prior's segment, C's rounds on the window's segment; a labelled sentence does not fly.

   The bar's chips and notes follow the kind of the sentence on screen: a closed-loop sentence — the outcome, the DA
   check and the corrections; a prior sample — the outcome, the DA check and the go-arounds; a round — the outcome, the
   reward and the loss of separation; a labelled sentence — none. The bar's ⓘ holds the notes on how to read the bar,
   the tabs and the chips, written for that kind (only the notes of a closed-loop sentence speak of words that the
   reading added). Their first line names the set and gives its intent line, with a link to the details page's "The
   set and the experiment".

   The bar's header is one line (D246): the tabs, the facts (the callsign, the chips, the live executor's line) in one
   region that takes the width left and is cut at its end with a fade, then the controls at their own width (the cursor
   readout, the switch "Words | p" of D247, Fly, Read-back, ⓘ). Only the tabs wrap, among themselves.

3. **The details page is the models' statistics (D134, D159).** Every stage has the details page (`TrainingDetails`),
   and the ⓘ of the panel's header is never disabled: it opens the page on its first section. With no session on
   screen, the page opens on its first section and says why it is empty. It has two sections, as the instruction-v3
   view's page had its models' table (`docs/apps/frontend/36-2026-09-20-training-module.zh.md` §4.9, §4.11):
   - **The set and the experiment:** the campaign's title, intent and design, the set's own line (item 5) and one line
     of provenance (the path of the readout or campaign the set was made from).
   - **The models' statistics:** one table. A row for each sentence kind that the set has, in the order of the bar's
     tabs: the labelled sentence flown by the executor ("closed loop"; in stage A one row for each Δ of the set), the base's samples, each
     post-trained round (stage C's and stage D's rounds), each row with its colour's swatch (item 11). Two groups
     of columns: **this set**, counted from the set's own sentences (the outcomes that the sample holds); **the formal
     readout**, from the counts that the results route answers (item 4): A, the executor's replay of the closed-loop
     sentences of the set's split at its Δ; B, the free generation of `source.readout` (the select days; the val days
     only for the set of the claimed readout, D109); C and D, each round's selection readout. The columns: landed,
     go-arounds / sentence (the go-arounds said, over the sentences; not a share), timed out (where the readout counts
     it), and in a window the losses of separation and the mean reward; each cell a share (or the rate) with its count
     beneath ("85.1 %", "851/1000"); a cell with no count is "—" (D160). The page
     computes shares and sums only.

   The page shows nothing else: the labelling counts, the losses of each epoch, the choice and its seed scale, the
   speed and the checks at a campaign's start stay in the stage's readouts and logs. The results route keeps its
   fields (no backend change for D159). What the route answers for each stage, of which the page reads the outcome counts:

   | Stage | Sections after "The set and the experiment" | Read from (named by the set's `source` / `model`) |
   |---|---|---|
   | A | **Labelling**: labelled and refused, the reasons of the refusals, by airport — train and select only · **Closed loop**: the executor's replay of the closed-loop sentences of each split of the set at each Δ (landed and each other outcome) | `instruction_language/<artefact>/readout.json` (its train and select blocks); `executor/<spec>/replay-closed-<split>-<Δ>s/replay.json` |
   | B | **Free generation**: the readout the set was made from — the outcomes by airport and by stratum, the sentences inside the selection and outside it (for a faulty track, for the outcome), the words per sentence beside the labelled ones; beside it the set's own sentences counted · **Training**: the loss per epoch on train and select, the best epoch · **Validation** (the base's val set only): the teacher-forced loss per step and per column, the share of the labelled words that the procedure masks block · **The choice**: each configuration's score over its folds, the seed scale, the chosen configuration | the free-generation `readout.json` of `source.readout`; `history.json` of the prior; `validation/readout.json` beside the base; `choice_configuration.json` of the campaign |
   | C | **Rounds**: each round of the campaign — the reward, landed, the losses of separation, the go-arounds; the start's readout · **The checks**: the labeller's and the executor's checks at the campaign's start | `campaign.json` and `round_<n>/round.json` of `model.campaign` |
   | D | **Rounds**: each round — W per commanded aircraft, landed, go-arounds, silent aircraft, the losses of separation by pair (multi-aircraft control D145), the share of informative groups · **The checks** | as stage C, of stage D's campaign |

   No answer of the route and no cell of the page shows a reading that the design keeps unshown: stage A's val block (vocabulary: the replay of the val days waits for the user; D85) is never
   read into an answer; B's Validation section and the free generation of the val days are shown only for the set
   exported from the base's claimed, written validation readout (D109; prior D119), and never the val counts of a run's
   identity (prior D120); stage C's validation readout is not shown until the post-training's design says so.

4. **The results route (D134).** `GET /training/results?stage=<A|B|C|D>&airport=<ICAO>&set=<id>`: the backend finds the
   set in that stage's index of that airport, reads only the files that the set's `source` and `model` name, each
   under `4dTrajectory/outputs/`, and answers the named fields of item 3's sections (never a whole file). A set whose
   files are elsewhere (a smoke set in a scratch directory) or missing gets an answer that names them, and the page says
   so: an airport that is no airport code 400, a set of another format 409 by name, a section whose file is of another
   format, elsewhere or missing that section's problem by name, the other sections shown (D139). It reads at each
   request and writes nothing.

5. **The intent.** `GET /experiments/intent?run=<set id>` reads `docs/learning/ts_transformer/experiments/intents.json` at each request (an
   entry committed later shows without a restart of the backend) and finds the set's id among the `runs` keys of every
   campaign. One campaign: the answer gives the campaign's id, title, intent and design and the run's line. No
   campaign (404), more than one (409: run keys are not unique in the registry, `S20_cv_s1337` is a run of two
   campaigns) or no run asked (400): the answer names the set and the campaigns found; the view shows it by name, and
   the set still opens. The view keeps an intent it found for the page's life. The backend writes nothing. The
   frontend shows an intent in the one form of the experiments picker (`ExperimentIntentBlock`, taken out of
   `ExperimentDetails` unchanged).

6. **The envelopes of the words (D135).** Every sentence on screen is drawn with the envelopes of its words, on the
   track they are judged on: the labelled sentence with the labeller's envelopes on the observed track; every sentence
   that the executor flew (stage A's and B's closed loop, B's samples, C's rounds) with the judge's envelopes on its
   flown track, each word from where the executor heard it. The export computes them, never the view. The views draw,
   for the sentence on screen only:
   - **lateral** (Draw "Heading bands"): each heading word's judged rows as a line on the ground under the judged track,
     and the rows where the track is outside the word's ±4.5° in red over it. Every line on the ground (these, and a
     track's ground trace) is dashed, at most 3 px wide and at 0.6 opacity, so that no ground line reads as a track in
     the air; the tracks in the air stay solid and opaque (D159, as the instruction-v3 view's §4.4);
   - **vertical** (Draw "Altitude tubes"): each altitude word's tube as a wall over the judged track's ground position,
     between its lower and upper edge, and the two edges as lines in the tube's verdict colour;
   - in the read-back window's charts: the heading bands, the tubes' edges, the speed bands.

   The selected word's envelope is highlighted as in stage A's view. Not drawn (the instruction-v3 view had them):
   the capture turn and its corridor (words of instruction-v3), and the observed track's envelopes under a model's
   sentence.

7. **Shared parts, not copies**, in the exports and in the views:
   - **One flown sentence.** One function of stage A's Training export (vocabulary §6 item 8, `flown_sentence`) gives
     the block of every sentence that the executor flew, in every stage: the outcome, the end cycle, the crossing with
     the evaluation's verdict (`crossing.evaluation`: the verdict, the failed gates, each gate's value with its bounds)
     and the DA check, the track to the outcome on the 2 s rows, unrounded (the rule of prior D127, now for every stage),
     the attitude and the envelopes. A stage adds only its own fields (B: the timeout, the blocked words; C: the
     reward, the loss of separation). The labelled sentence keeps
     `envelopes` on the observed track.
   - **One writer of the Training files.** The index and set reading and writing (`listed_set`, `read_index`,
     `serialise`, the atomic write, `require_writable`, `write_set`) is one definition in `data_pipe/labeller/training_files.py`,
     given each stage's constants (its index file, its schemas, its set kind).
   - **The views.** One reader of the flown-sentence block and its envelopes (stage A's) for every stage; one hook that
     loads a set; one set chooser; one item list; the bar's tabs; the details page and its state, given to every
     session; the Draw box with the envelopes' switches; the intent block. `ProblemBox` and `trainingText` stay the one
     definition of problems and outcome words. Each stage keeps its reader of its own fields, its session and its
     sections.
   - **Formats and sets.** The sample formats of the stages have their own names (outline principle 8, §7). The exports
     open the base, the folds and the artefact read-only and write only under `apps/frontend/public/data`; the base's val
     set is the claimed readout's sentences flown again, no new read of the val days (D109).
8. **Tests and the check.** Vitest for each shared part and for the envelopes of each stage's sentences, on fixtures
   that the exports write (§2 item 2); pytest for the exports and the backend's routes; the browser check of §2 item 6 in
   each stage. The tests and the check of the layout's build: the log (§L3).
9. **Who builds the view:** fronter (D154, §8).
10. **The model's speed (D136).** A runner
    (`experiments/model_speed.py`, with its tests and an entry in `docs/learning/ts_transformer/reference/runners.md`) measures it on fixed
    inputs:
    - **What:** a model run (stage B: the base; stage C: a chosen round, with its traffic attention and the
      separation masks), speaking select-day flights (B) or select windows (C) to their end through the shared step of a
      closed loop (prior §7 item 7; C's window loop), one sample at temperature 1. No val or test day is read.
    - **Times, each apart:** the prior's step of a row (its inputs, the model with its cache, the masks, the draw; in C,
      the traffic attention and the separation masks too) and the executor's steps of the row; on the GPU each timed
      between two synchronisations; the first 20 rows after loading are not timed.
    - **Settings** (Claude's proposal; the user may change them): the CPU with one thread (as the closed loop runs) and
      the GPU; one aircraft at a time (the time a controller in the loop waits) and a batch of 400 (free generation's
      chunk in B5; the 100 drawn flights repeated in turn, copy k of a flight its sample k, D139); 20 flights or
      windows of each airport (seed 1337).
    - **Readout:** for each setting, the time of a row (p50, p95, largest, in ms), of a sentence (s), the rows per
      second, and the share of Δ = 4 s that one row takes (the prior's step and the executor's); the device, the torch
      version, the threads, the load of the host at the start and the commit, as information. Written into a new
      directory, `4dTrajectory/outputs/POOLED/speed/<model run>_<date>/` (never into the read-only directory of the
      model). It runs with no other job on the host or the GPU (outline §5 rule 13).
    - **The sample:** a seeded draw of the select-day flights (B) or of the selection windows (C), `--per-airport`
      an airport (default 20), each window at its place with its readout's numbers; a batched setting draws at least
      its batch, an equal share an airport; `speed.json` records the draw (D178 (8)).
    - **Not in the sets:** `model_speed` writes its own `speed.json`; no Training set names it and the results route
      does not read it (the user, 2026-10-08, D178 (7)); a page that shows speed reads that file. The details page
      does not show it (D159). Stage A's view keeps the executor's time on the live line.

11. **The colour of each kind of sentence (D159).** As the instruction-v3 view gave each model its colour
    (`docs/apps/frontend/36-2026-09-20-training-module.zh.md` §4.8, its palette checked on the bar's surface `#0f131e`):

    | Sentence | Colour |
    |---|---|
    | The observed track (the labelled sentence's), always drawn | near-white `#e2e8f0` |
    | The labelled sentence flown by the executor (closed loop) | teal `#14b8a6` |
    | The base's samples (stage B) | magenta `#d946ef` |
    | A post-trained round (stage C) | yellow-green `#a3e635` |
    | Stage D's model | raspberry `#b82e7a` |
    | A landed outcome (a tab's dot; a landed other round) | green `#16a34a` (`TRAINING_DECISION_PASS_COLOR`; OKLab ΔE ≥ 11.9 from the yellow-green: D177 (1), D178 (5)) |

    Every round of one model has the model's colour; the tab names the round. The colour draws the flown track in 3D
    and its ground trace, the flown line of the read-back charts, the legend's swatch and a swatch on the bar's tab; a
    model's name and its numbers are in the body text's colour with the swatch beside them (raspberry's contrast is
    3.3:1, enough for lines and swatches, not for text). The live executor is blue on the drawn
    flown path and red when any of its segment is more than 25 m off it or ended otherwise (the user, 2026-11-22). One map in
    `utils/trainingWordColors.ts`; no colour is written elsewhere.
12. **The probability of a model's word (D238).** A sentence that a model said (stage B's samples, stage C's and D's
    rounds) carries, for each row, the probability of each column's word in the distribution the model drew it from
    (`TrainingReading.wordProbability`; null in a row given to the model). The sentence bar shows it three ways
    (`TrainingSentenceBar.tsx`). The band's fill is as strong as the probability, from opacity 0.04 to 0.45, so a pale
    band is a word that the model was not sure of; the yellow outline shows the selected word (D246). The switch
    "Words | p" in the header makes the bands say their probabilities instead of their words ("—" for a row given to the
    model; D247). The band's tooltip and the step number's give the number (`formatProbability`: three decimals, a power
    of ten below 0.001), and while a word is selected a chip of the header gives its probability (D246). The tick at the
    band's left is only the word being said (D247). The labelled sentence and the closed-loop reading's have no
    probability: fixed fills, their words, the switch disabled. One reader (`parseWordProbability` in `data/trainingSample.ts`) for stages B, C and D; one writer
    (`data_pipe/labeller/training_files.py` `word_probabilities`) for their exports. A sentence of a set exported before D238
    has no `wordProbability`: the reader reads it as not recorded, and the bar draws it as a sentence that no model said
    (D245).

---

## 4 The view of stages A, B and C

What each stage's view shows, as its milestone built it (the specifications: vocabulary A23, prior B6 and post-training
C11 in the stages' implementation logs) and as §3 lays it out, with the cursor slider (§6.1).

### 4.1 Stage A: the words and the closed loop (vocabulary A23)

- **Sets.** For each airport, a seeded sample of select and train flights (seed 1337), from the formal artefact: the
  observed track; the labelled sentence on the 2 s rows; at Δ = 2, 4 and 8 s the closed-loop sentence, each correction
  word marked, and its flown states; the judge's outcome (`landed` is the evaluation's verdict, vocabulary D196),
  the verdict and the DA check; the attitudes.
- **View.** The five columns (runway and G, heading relative to the course of R, altitude above E, angle, speed); the
  correction words marked; a tab for each Δ; the flown path beside the observed one; the outcome, the evaluation's
  verdict in one line (the read-back window, the replay line) and the DA point.
- **Live.** A click on a word flies its segment with the single-flight executor (`simulation/executor/single.py`, the C++ `Single`) under the
  formal artefact's executor spec (`POST /autopilot/segment`). The view refuses an old format by name.

### 4.2 Stage B: the prior's sentences (prior B6)

- **Sets.** Each fold of B5 at its held-out airport (the flights of its free generation) and the base model's one
  validation readout (only when claimed, D109). For each flight: the observed rows before the first predicted step; the
  prior's sentences side by side and their flown states, each flown again and equal to its readout within the
  executor's bound, its track unrounded (D127); stage A's closed-loop sentence of the same flight; the outcome and the
  DA check of each; at each row the words that the procedure masks blocked. The region, the OCS floor, the DA and the
  entry height of each candidate are the airport's procedure file, not the set's (§7).
- **View.** Stage A's view with the prior's sentences: a tab for each sample and the closed loop; the blocked words at
  the cursor; the procedure's limits drawn; the outcome.
- **Live.** A click on a word flies its segment with stage A's executor (`POST /autopilot/prior-segment`), refused past
  the executor's bound from the exported track or with another outcome (D127). The base's val set opens and flies; no
  other set with a val flight opens (D109).

### 4.3 Stage C: the window of traffic (post-training C11)

- **Sets.** Windows of recorded traffic with the commanded aircraft flown on the words of each round of the
  post-training and the other aircraft on their records; the separation judge's events; each round's outcome; the
  rounds side by side.
- **View.** The commanded aircraft's five columns in the bar; the other aircraft by role in the scene (recorded: slate;
  inserted, kind A: pink; moved, kind D: amber); a loss of separation as a dashed red line between the two aircraft
  at the loss's time, each in a hollow ring, with the distance and the distance required (the user, 2026-11-22: a solid
  line is a track, a filled point an aircraft; the procedure's OCS floor is a translucent surface as wide as the procedure region, the end of a flown trajectory a hollow
  square, or the ring of the loss that ended it). The list names a window's runway as
  its recorded runway; the shift of a window A is shown in days or hours; the cursor starts at the window's row 0, so
  that the other aircraft show from the start (D129). The start's tab, its statistics row and its readout name the
  model the campaign starts from: the base (D29), or the round of another campaign (post-training D162), read from the set's `model.settings.start`; one function gives the name.
- **Live.** A click on a word flies its segment in the window (`POST /autopilot/window-segment`), the other aircraft on
  their records.

---

## 5 The view of stage D (D156)

Stage D commands every arrival of a window's span (multi-aircraft control D152). Its view is stage C's window view in
which a window holds several commanded aircraft. It shows one thing more than stage C's: who the model commanded and
how each of them ended. One aircraft's sentence is on screen at a time, as in every stage.

### 5.1 The left panel

- **The stage switch** offers D where the airport has stage D's index; **the set chooser** as in every stage.
- **The item list:** the windows, with the four columns of every stage: the callsign (the anchor's, with "+k" for its
  k other commanded aircraft); the runway (the anchor's recorded runway, as D129); the stratum (the window's kind: real,
  or compressed with its c); the outcomes (the commanded aircraft landed of all in the last round, for example 5/6;
  each round's in the tooltip). An aircraft is counted as the readouts count it (multi-aircraft control D144): one that
  answers for a loss of separation is `lost_separation`, also when it is flown on, silent, to a landing
  (`countedOutcome`, `trainingWindowSample.ts`); the list, its tooltip, "this round", the rounds summary and the
  statistics read this one rule, and the aircraft line keeps the end it was flown to with its silent row.
- **The readouts**, one line each:
  - this round: W and the count of commanded aircraft, landed, go-arounds, silent aircraft, the losses of separation
    (between commanded aircraft; with recorded aircraft);
  - this aircraft: its callsign, its outcome and its reward r in the round, the row from which it is silent (if it
    is), its join time in the window;
  - the window: its kind and c, its commanded aircraft, the most recorded aircraft at one time.
- **The aircraft strip** (§5.2), one line.
- **The cursor slider** (§6.1), for the selected aircraft's sentence.
- **The Draw switches:** the envelopes' first (§3 item 6, the selected aircraft's sentence only), then "Other commanded
  tracks" (on at the start), then stage C's.

### 5.2 The aircraft strip

One line of the left panel that shows the window's commanded aircraft and chooses one:

- one small square for each commanded aircraft, in the order in which they join the window; its fill is the aircraft's
  outcome in the round on screen (`trainingOutcomeColour`); on the Labelled tab, every square is neutral;
- a silent aircraft's square has one diagonal stroke; the selected aircraft's square is outlined;
- after the squares, on the same line: the selected aircraft's callsign and "k of n";
- a click on a square, or on a commanded aircraft in the scene, selects it; the keys `[` and `]` select the one before
  and after; the tab stays, and the cursor keeps its instant (§6.1);
- a window with one commanded aircraft (every window of stage C) shows no strip.

### 5.3 The sentence bar

The selected aircraft's sentence, with stage C's tabs: Labelled (the labeller's reading of the aircraft's recorded
flight) · Start · r1 · r2 …. The bar's first chip names the aircraft ("AAL123 · 2 of 6"). The chips of a round: the
aircraft's outcome, its reward r, its silence (from its row) or its loss of separation; the window's W of its count as
the last chip. The bar's ⓘ notes of a round tell how r and W are read (multi-aircraft control D140, D141). A word of
the sentence on screen flies live (§5.5).

### 5.4 The scene

- **The selected aircraft** as stage C's commanded aircraft: its observed rows, its flown track of the round in the
  colour of stage D's model (§3 item 11), the envelopes of its words, its live flight in blue.
- **Every other commanded aircraft:** its flown track of the round in the same colour, thinner and at half opacity, and
  its model at the cursor, from the row it joins to its end. Draw "Other commanded tracks" hides the tracks, never the
  models.
- **A silent aircraft:** its track from the row it became silent dashed, in the slate of the recorded traffic: from
  there it flies on its words in force and the model no longer speaks to it (multi-aircraft control D144).
- **The recorded aircraft** as in stage C.
- **Each loss of separation of the round,** between any two aircraft, as stage C draws one: a dashed red line between
  them at the loss's time and a hollow ring at each, with the distance and the distance required. A loss that the records
  also have and that no commanded aircraft answers for (multi-aircraft control D145) is thinner and fainter (the user,
  2026-11-22: every loss is dashed).

Stage D adds no colour beyond its model's (§3 item 11): its model's colour is a commanded aircraft, slate is traffic,
red is a loss, as in stage C.

### 5.5 A live flight

A word of the selected aircraft flies its segment in the window (`POST /autopilot/window-segment` with the aircraft
named, and the stage, D177 (3)): the selected aircraft flies the words from its state at the word's row; every other aircraft, commanded or
recorded, flies its states of the round and does not react. The answer is refused past the executor's bound from the
exported track, or with another outcome, as every live segment (D127).

### 5.6 The details page

The two sections of §3 item 3: the models' statistics of stage D's rounds, with the losses of separation by pair
counted once a pair; the results route takes `stage=D` and reads stage D's campaign. A campaign's start has no
readout of stage D's windows: a round of stage C was read on stage C's windows, and the base (multi-aircraft control
D200) on none; the route answers why.

### 5.7 The set and its format

- **The window sample of stages C and D** (one format, §7): a window holds its kind
  and c; its commanded aircraft, a list — each one's dataset id, its join offset from the window's row 0 (s), its move
  in a compressed window, its labelled sentence, and each round's flown sentence (vocabulary §6 item 8's block, with
  its envelopes) with its reward and the row from which it is silent; the recorded aircraft on their records; each
  round's losses of separation — the two aircraft, which ones answer, the distance and the distance required, and
  whether it costs W. Stage C's export writes one commanded aircraft.
- **The indexes:** stage C's `index_post_v5.json`, stage D's `index_multi_v3.json`; one index format for both; the
  stage is the file's.
- **D's sets** (`campaign/multi_training_export.py`, stage D's parts of the one export of stages C and D, `experiments/campaign_training_export.py`; multi-aircraft control §10): a seeded draw of the select
  windows of each airport from the formal campaign (seed 1337), every round; a smoke set from MC4's smoke.
- **The window segment** takes the aircraft: a new request name on both sides.
- **Sets of listed windows** (post-training D176): the shared export takes `--windows <list>` (a `ts-window-list-v1`
  of select windows) in place of its draw, for stages C and D (each stage's `StageExport.find`: a listed window by its
  identity among the campaign's select windows; the numbers of the set's seed and the window's place in the list). The
  cohort of a set is one of two forms, `drawn` (the fields of v4's cohort) or `listed` (the list's path, sha256,
  sentence and count, the seed of its numbers and the airport's listed windows not found, `notFound`); the details
  page's first section says which, and gives a listed set's sentence and the flights not found.

### 5.8 What stage D's view does not have

No view of the branch groups or of the varied aircraft, no map of the attention between aircraft, no second chooser of
the sentence, no table, and no sentence of more than one aircraft on screen at a time. The readouts and the details page
give the counts; the scene gives the place.

---

## 6 Shared controls

### 6.1 The cursor slider (D155)

- **Where:** the left panel, one line under the item's readouts, in every stage, for the sentence on screen. With no
  sentence on screen it is disabled and says "choose a sentence".
- **Form:** on the left, Play / Pause and the time at the cursor ("t 128 s"); then the track, 12 px high, with the thumb at
  the cursor and the stage's marks on it; on the right, the playback speed (1–50×, 10× first).
- **Axis:** stages A, B and C: the sentence's, from its row 0 to its last row, on the flight's clock. Stage D: the window's
  scene (the user, 2026-10-12: several aircraft are commanded), from the window's row 0 to where the last of its aircraft
  stops, at the records' 2 s rows, on the window's clock ("scene t 128 s"). The cursor stays the flight time of the
  aircraft on screen; the axis says where its own 0 is on that clock.
- **Input:** drag the thumb; a click on the track puts the thumb there; with the slider focused, ← and → move one Δ row
  (one 2 s row on a labelled sentence), Shift with ← and → ten rows, Home and End to the first and the last row. It is
  a `role="slider"` element with `aria-valuenow` (the row) and `aria-valuetext` ("t = 128 s, row 32 of 210").
- **State:** it reads and writes the one cursor of the view (`trainingCursorS`, `useTrainingCursor`); every reader of
  the cursor follows it: the aircraft in the scene, the word and the runway in force, the traffic, the bar's cursor
  line, the read-back charts. **Play** moves the cursor on along the axis at the chosen speed: the exported tracks play;
  nothing is flown (not the live executor) and no Cesium clock runs. Play at the end starts from the axis's 0; the playback
  stops at the end, on another flight (stage D: another window; its aircraft and rounds keep the scene and keep playing),
  when the slider is dragged or keyed, and outside the Learning task.
- **Marks on the track** (each stage's session gives a list; the slider draws them; no stage draws a strip of its own):
  - every stage: a tick at the first predicted step;
  - A: a tick at each row with a correction word;
  - B, on a sample's tab: the probability of "go-around" at each row as a line (the line of B's former strip); B's
    readout line "At the cursor …" stays above the slider;
  - C: a red tick at each loss of separation that the aircraft on screen is in;
  - D: a red tick at each loss of separation of the round, between any two aircraft, and a slate band from the
    aircraft's silence to its end.
  The marks use the view's existing colours.
- **In a window** (stages C and D) the cursor keeps the window's instant: a change of the round or of the selected
  aircraft keeps the cursor's UTC time where the new sentence has it (stage D: wherever the window's scene has it, also
  before the new aircraft joins or after it ends), else puts it at the nearer end of the axis.

### 6.2 One definition of each part

A part that two stages use is one definition (§3 item 7). The shared parts of the view:

| Part | Where | Used by |
|---|---|---|
| The panel's header, its ⓘ and the stage switch | `components/TrainingPanel.tsx` | A, B, C, D |
| The set chooser, the item list, the set and the experiment | `components/training/SetParts.tsx` (`SetChooser`, `ItemList`, `ExperimentSection`) | A, B, C, D |
| The Draw box and its switches, the details link, the readout line, the details page's state | `components/training/PanelParts.tsx` (`DrawBox`, `LayerSwitches`, `DetailsLink`, `ReadoutLine`, `useDetailsPage`) | A, B, C, D |
| The details page and its sections | `components/training/TrainingDetails.tsx`, `StatisticsSection.tsx` | A, B, C, D (C and D: the same section parts) |
| The bar's tabs | `data/trainingTabs.ts` | A, B, C, D |
| The sentence bar, its chips and its cursor | `components/TrainingSentenceBar.tsx` | A, B, C, D |
| The read-back window and its charts | `components/TrainingReadbackWindow.tsx`, `components/training/TrainingWindow.tsx`, `Readback*.tsx`, `chartKit.tsx`, `chartMarks.tsx` | A, B, C, D |
| A set's loading, its intent, its results | `hooks/useTrainingSet.ts`, `data/trainingSetIntent.ts`, `data/trainingSetResults.ts` | A, B, C, D |
| The track with its envelopes, the aircraft at the cursor, the live flight | `hooks/useTrainingTrackLayer.ts`, `useTrainingAircraftLayer.ts`, `useTrainingLiveLayer.ts` | A, B, C, D |
| The cursor slider | `components/training/CursorSlider.tsx` | A, B, C, D |
| The window view: its reader, session, scene layer, live request | `data/trainingWindowSample.ts`, `components/training/TrainingWindowSession.tsx`, `hooks/useTrainingWindowLayer.ts`, `data/trainingWindowAutopilot.ts` | C, D |
| The aircraft strip | `components/training/AircraftStrip.tsx` | D (C: hidden) |

Each stage keeps its reader of its own fields, its session and its sections. `ProblemBox` and `trainingText` stay the
one definition of problems and outcome words.

---

## 7 Formats

Every changed format gets a new name; the view refuses an old one by name (outline principle 8). The formats in force:

| Stage | Index (file, format) | Sample |
|---|---|---|
| A | `index_v5.json`, `aeroviz-training-index-v3` | `aeroviz-training-sample-v13` |
| B | `index_prior_v3.json`, `aeroviz-training-prior-index-v3` | `aeroviz-training-prior-sample-v7` |
| C | `index_post_v5.json`, `aeroviz-training-window-index-v5` | `aeroviz-training-window-sample-v9` |
| D | `index_multi_v3.json`, `aeroviz-training-window-index-v5` | `aeroviz-training-window-sample-v9` |

**The procedure file** (the user, 2026-11-14: the procedure is the runways', not a set's). One file an airport beside the
indexes, `procedure_v1.json` (`aeroviz-training-procedure-v1`, `campaign/training_procedure.py`): the airport, the masks'
name, the candidates in order and, for each, the region's outline, the OCS floor along the course (its origin and angle
beside its points), the DA point and the entry point at the FAF, heights MSL. The exports of stages B, C and D write it
where there is none, leave it where it holds the same text and refuse where it holds another. The view draws the limits
of every set of stages B, C and D from it, and refuses it unless it is the set's airport's and names the set's
candidates in order. The samples B v7 and C/D v9 hold no procedure block; the samples B v6 and C/D v8 (each with a block
of its own, the glidepath lower edge) are still read and their block is not (the user's choice: the view draws the OCS
floor for every set). The blocked words of a prior sentence are listed by column: B v7 lists heading, altitude and
angle (`TRAINING_PRIOR_BLOCKED_COLUMNS`, the masks' columns; the heading column is rule 4's, empty where it was off),
B v6 lists altitude and angle (`TRAINING_PRIOR_EARLIER_BLOCKED_COLUMNS`) and its heading reads as not recorded;
another list is refused by name.

**A departure in `window-sample-v9`** (the user, 2026-11-22, permitted without a new name): the traffic of a campaign at the
level `departures` holds recorded departures (`kind`), whose `landingS` is null and whose `runway` need not be a candidate;
an arrival's fields are as before, and no view reads `landingS`.

The live segments: `aeroviz-autopilot-segment-v11` (stage A), `aeroviz-autopilot-prior-segment-v2` (B),
`aeroviz-autopilot-window-segment-v4` (C and D). The sets published in older formats are not read. The names before
these: the log (§L3). C/D's index v5 and sample v8 (2026-10-24): a listed cohort's seed and windows not found
(post-training D176 (3)). Since 2026-10-19 the sample formats B v6 and C/D v7 (now v8) hold each model sentence's `wordProbability`
(D238); a set exported before has none and is read in the same format (D245). A set of stage B is exported from a
free-generation readout of `ts-prior-free-generation-v6` (since 2026-11-14: the blocked heading words and the
mask groups `masks` in its config; v5 is refused by name).

## 8 Who and where

**Fronter** (D154) builds and keeps the Training view. It changes the files of §1, the Training exports
(`experiments/training_export.py`, `experiments/prior_training_export.py`, `experiments/campaign_training_export.py`
with `campaign/window_training_export.py` and `campaign/multi_training_export.py`) and the Training files' modules (`data_pipe/labeller/training_files.py`,
`prior/training_files.py`, `post/training_files.py`), with their tests. It changes no other code of a stage; what it
needs of a stage's public interface goes to that stage's document first (outline §5 rule 1). The rules of outline §5
hold: a review before each commit, explicit paths, light tests while a campaign runs (rule 13: Vitest and pytest of the
changed files on few workers), smoke exports only in a scratch directory, a formal export only on the user's order, the
test stack and the browser check of §2 items 5 and 6. A change of the view or of the backend waits for the user's
permission.

The milestones F0–F5 are done; their specifications are in the log (§L4) and in fronter's log. The report of a new
milestone gives the code index of the parts (§6.2) and the formats (§7); Claude moves each finished milestone's
specification to the log.
