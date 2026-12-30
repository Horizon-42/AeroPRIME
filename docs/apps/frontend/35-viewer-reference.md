# aeroviz-4d — viewer contracts and gotchas (reference)

Full text behind the index lines of `apps/frontend/CLAUDE.md`, moved here VERBATIM on 2026-09-16 so that
file stays a short index (it is injected into every session that touches the tree). Only the
`### <ID>` headings and the dated **Correction / Note** paragraphs are new; every heading has
exactly one index line in that CLAUDE.md ending in its ID (`grep -n '^### # ·' docs/apps/frontend/35-viewer-reference.md`).

**Maintenance: when a fact here changes, edit it HERE and keep its index line true; a new fact
gets a new ID here and ONE new line in the index.**

## Utility modules

### AV1 · `EVALUATION_REPORT_SCHEMA_VERSION` mirror; the reader accepts that version only

- `src/data/evaluationReport.ts` exports `EVALUATION_REPORT_SCHEMA_VERSION` as a declared
  MUST-match mirror of `judge.metrics.REPORT_SCHEMA_VERSION`; fixtures import it, never
  restate it (see `simulation/judge/CLAUDE.md`). `isEvaluationReport` accepts that version
  only. On 2026-11-15 all 280 published reports were v9, so the v5 (pre-speed-gate) and
  v6–v8 (stall-anchored speed gate) classes, their banners and the v5-only hiding of the
  speed columns were deleted (the user, 2026-11-15). A report of another version is refused.

### AV2 · `categoryResultSource` is the one result-source classifier

- `utils/trajectoryResultSources.ts` → `categoryResultSource` is the ONE classifier
  splitting comparison categories into `optimization | prediction | experiment` (Evaluation's
  "Result source" selector and `EvaluationSummary`'s presentation both key off it).
  Optimizer publishes never stamp `resultSource` — an absent field ⇒ optimization; a
  prediction is known by `resultSource: "prediction"` only (the `ts_` key prefix, a marker of
  publishes before `resultSource`, was deleted 2026-11-15: no published key used it). Don't
  re-derive this split locally.
- **A campaign's category (it carries an `experiment` block) is listed where `data/experimentCampaigns` puts it** (the
  user, 2026-11-15): each campaign has a `source`, a run may override it (`runs[name].source`). Experiments holds only
  Learning's sets; the base model's and the baselines' test tracks are Prediction, the optimizer's test tracks
  Optimization. Their `categories.json` entries keep `resultSource: "experiment"` — the routing is the frontend's, no
  data changes. In the Prediction/Optimization pickers such a category is named by its run (`shownCategoryLabel`);
  `EvaluationSummary` judges it as tracks (ADE/FDE, pass rows) wherever it is listed (AV67).
- **A test records publication counts the base model's selection** (the user, 2026-11-15: "不要搞得前端数据和论文都对不上"):
  its `experiment.flights` (the selection's flights at the airport, stamped by the publisher from the records runners
  R97/R98, which keep only those flights) is the denominator of the card's rows "Landing rate (any runway)" = groups
  `solved` + `otherRunway` over it (the thesis's landing rate), "Pass rate (observed runway)" = `solved` over it and,
  for the optimizer, "Solve rate" = its tracks over it; "Flights" replaces "Trajectories". A category without
  `flights` shows "Trajectories" and "Pass rate (observed runway)" from its evaluation block.

### AV3 · `ExperimentPicker` + `ExperimentDetails`

- **Experiments picker = `ExperimentPicker`** (a trigger in the panel that opens a portalled
  two-pane browser: campaigns as collapsible headings by their id, runs by name and records,
  a filter over names/parameters, the hovered run previewed) **+
  `ExperimentDetails`** (the campaign, the names and every parameter as a named row by section; the browser's detail
  pane only — the panel shows no copy since 2026-11-15, AV67). They read the publisher-stamped `experiment.runName / variantLabel /
  parameters` — optional in the types (an unstamped publish falls back to the flat `label`),
  but SHAPE-checked when present, so a malformed one empties the
  airport's picker like any other field; `npm run check-publication` names
  `experiment.parameters[i]`. The `experiment.intent` block is not read (2026-11-09, AV63). **A run's categories (one per
  dataset split) each carry their own rows** (the split, its flights and numbers): the Details window's subtitle reads
  the category in view (`experimentOptionOf`), the browser's option the preferred split's category (the user, 2026-11-14: the card
  said "split: select" with Training shown). **Only what a reader can read is shown** (the user, 2026-11-14/15: "不显示",
  "原则是 用户能看懂吗？"): not the checkpoint, not a row whose name is a code name (`random_train_anchor_l1_share`:
  the archived one-tier runs' settings) or whose value is a path, a fingerprint, an id (`closed_loop_v24_20261113`) or
  a lone letter (a stage); `True`/`False` read yes/no (`utils/shownValue`). The data keeps every row.
  **Only the current campaigns are shown, by name** (the user, 2026-11-15): `data/experimentCampaigns.SHOWN_CAMPAIGNS`
  lists them with their titles and, where the stamped run name is a code name, the run's name; `useComparisonCategories`
  drops an experiment category of any other campaign (the archived one-tier runs of 2026-08/09 — on disk, read by no
  view); the trigger, the browser's headings, the details card and the summary's heading (`experimentHeading`) show the
  names, never the campaign id or the stamped label; a variant that only repeats the run's name is dropped. A new
  campaign is shown once it is added to the list. Grouping/filtering:
  `trajectoryResultSources.experimentGroups` / `experimentMatches`.

## Gotchas (recurring, verified)

### AV4 · Vite must never watch `public/data`

- **Vite must never watch `public/data`** (`vite.config.ts` → `server.watch.ignored`). chokidar
  takes ONE inotify watch per file and that tree is ~40k files (39,307 local-terrain `.f32`
  heightmap tiles), so a single dev server ate 41,260 of the system's 65,536
  `fs.inotify.max_user_watches`. Two at once — e.g. a forgotten `nohup npm run dev` from an
  earlier session still holding the port — blew the limit and vite died on boot with
  `ENOSPC: System limit for number of file watchers reached`, which the supervisor then
  restart-looped (frontend dying at ~2 s, backend healthy the whole time). With the ignore rule:
  **363 watches**, 113× less. Nothing under `data/` is a build input (git-ignored generated
  output, fetched over HTTP at runtime), so watching it only ever bought the crash.
  Symptom to recognise: `Port 5173 is in use, trying another one…` plus a restart streak means a
  stale dev server is alive — `ss -ltnp | grep 5173`, and count a pid's watches via
  `/proc/<pid>/fdinfo/<fd>`.

### AV5 · a RUNNING dev server never sees a newly published category

- **…and the price of that ignore: a RUNNING dev server never sees a newly published category.**
  Vite caches the public-directory file list and refreshes it from the watcher — exactly what
  `server.watch.ignored` switches off for this tree — so a comparison directory created after the
  server booted 404s and the SPA fallback returns `index.html`. The frontend reports it as
  *"Expected JSON from …/comparison_index.json, but received HTML. The airport data file is
  probably missing"* — about a file that is on disk and readable. `categories.json` keeps working
  (it existed at boot; only its CONTENT changed), so the picker lists a category it cannot load,
  and that combination IS the signature. Fix: restart the frontend dev server after publishing
  NEW categories; `curl -o /dev/null -w '%{content_type}\n' <index url>` says which side you are
  on (`application/json` = served, `text/html` = fallback). Overwriting files that already
  existed at boot needs no restart. Verified 2026-09-07 on the anytime publication.
  **Restart = kill the `vite` NODE process, not the `npm run dev` wrapper**: under
  `start_app.sh` killing npm alone leaves the node grandchild holding 5173 and
  still serving the stale list, the supervisor relaunches npm, and the new vite silently binds
  5175 — the app looks restarted while the old process still answers on 5173 (2026-09-07,
  three attempts). `ss -ltnp | grep 517` shows which pid owns which port.

### AV6 · an EMPTY picker on every airport is the manifest validator

- **An EMPTY picker on every airport after a publication is the manifest validator, not the
  server.** `airportData.ts::EXPERIMENT_PREDICTION_OUTPUTS` mirrors the package's
  `config.PREDICTION_OUTPUTS`; the publisher writes `experiment.predictionOutput` straight from
  the run's config; `isComparisonCategoriesManifest` is `.every(isComparisonCategory)`, so ONE
  category with an unlisted output empties the whole airport's list. Signature: every file
  answers 200 `application/json`, a restart changes nothing, and the console says
  `comparison categories for <ICAO> is not a valid manifest`. It happened with `closure`
  (2026-09-07) and again with `plan` (2026-09-12). The mirror is now pinned by
  `learning/ts_transformer/tests/test_frontend_mirrors.py` — adding an output to the package
  fails the ts suite until this list learns it — and `npm run check-publication` (above) is the
  check to run at a milestone or when results are explicitly published: it answers "picker
  loads" / "picker BROKEN: [category] field value" instead of a bare HTTP 200.

### AV7 · `.flight-ops-panel` has `backdrop-filter`

- **`.flight-ops-panel` has `backdrop-filter`** → it becomes the containing block for
  `position:fixed` descendants AND clips overflow; floating windows must render via React portal
  into `document.body`.

### AV8 · aircraft CZML uses `forwardExtrapolationType: HOLD`

- **All aircraft CZML sets `forwardExtrapolationType:"HOLD"`** — `position.getValue` returns the
  frozen final position forever forward; any outward time-walk must stop when the position stops
  changing, not only on null.

### AV9 · Cesium `Clock.tick()` LOOP_STOP preserves overshoot

- **Cesium `Clock.tick()` LOOP_STOP wrap preserves overshoot**
  (`currentTime = startTime + (currentTime − stopTime)`); use `clock.onStop` (fires at the stop
  time for both CLAMPED and LOOP_STOP) for exact end-of-playback emits — never elapsed-based
  heuristics.

### AV10 · CZML clock intervals use `iso_ms`

- **CZML document clock intervals must use `iso_ms`** — second-precision `iso()` truncation made
  the clock stop up to 1 s before the last sample (~25–75 m phantom position error).

### AV11 · comparison-overlay entities are time-windowed

- **Comparison-overlay entities are TIME-WINDOWED — an empty scene is not a broken overlay.**
  Each group only shows inside its own availability interval, so at a clock time outside it the
  map is legitimately blank. Pause inside a window before diagnosing (≈08:09 UTC on the KRDU data).

### AV12 · the comparison reference uses the `arrival` track window

- **The comparison reference must be requested on the `arrival` track window**, not the full
  track — see `apps/aeroviz_backend/CLAUDE.md` (median 5055 m of apparent "model error" otherwise).

## Comparison CZML colour contract

### AV13 · group status and the verdict-colour repaint skip

Group status lives on entity `properties.status` ∈ solved/offTarget/failed. The reference is not in
the comparison CZML (a logical id `ref-<group>`, drawn from the observed layer; the embedded copy
and its white / dark-red / dark-amber colours were deleted 2026-11-15); simulator/result path bakes
bright yellow `OFF_TARGET_COLOR` (255,205,40) + "(off target)" name; optimizer plan keeps legend
orange/cyan. **The frontend repaint skip is keyed on "a verdict colour was baked", NOT on
`status` alone** — reference always, plus off-target optimizer/simulator paths.

### AV14 · `states_schema` dispatch and the `look-` entity

`comparison_sources.states_schema` dispatches on the record keys
(`optimizer_states`/`simulator_states` → `opt-` + `sim-` entities; `predicted_states` +
`observed_states` → `pred-` (purple `PREDICTION_COLOR`, kind `predicted`) **plus `look-`**
(same RGB at alpha 85 `LOOKBACK_COLOR`, kind `lookback`) — see the anchor-shift gotcha in
`learning/ts_transformer/CLAUDE.md`).

### AV15 · predictions never get the off-target bake

**Predictions never get the off-target bake** (`mark_off_target = off_target and schema ==
"optimizer"`): a forecast essentially always misses the 106.75 m gate, so marking it repainted
27/27 groups yellow and the kind colour was never visible. Their `status` stays accurate and they
ARE repainted from the legend — so `PREDICTION_COLOR` and the TS legend entry are not required to
agree.

### AV16 · `look-` takes its forecast's verdict colour, faded

**`look-` takes its forecast's verdict colour, faded — never a hue of its own.** The frontend
paints BOTH prediction halves from the group status (pass green / fail red / indeterminate gray);
the input window is separated from the forecast by `COMPARISON_KIND_ALPHA.lookback` (85/255)
alone. The purple `COMPARISON_KIND_COLORS.predicted`/`.lookback` is only the no-verdict fallback.
A distinct input hue reads as a third kind of result rather than as the first half of one track,
which is why this is a contract and not a preference. The builder still bakes purple into both —
that divergence is a known open item (see the README's "Future Improvements").

## Comparison CZML is split by group count, not by runway alone

### AV17 · one CZML per runway stops working at thesis scale

- **One CZML per runway stops working at thesis scale.** At 38–54 KB of CZML per flight a
  2,000-flight runway is a single ~100 MB file, and the viewer `JSON.parse`s a whole file to
  show even one sampled group (the existing KRDU 23R prediction CZML is already 153 MB).
  `build_scenario_comparison_czml.py --max-groups-per-czml N` splits each runway into
  `comparison_<ICAO>_<RW>_pNNN_<generation>.czml`.

### AV18 · the split is transparent to the frontend

- **The split is transparent to the frontend by construction**: every
  `comparison_index.json` group record carries its own `czml` field and
  `selectComparisonGroups` derives the file list from those (`[...new Set(groups.map(g =>
  g.czml))]`). `prune_unreferenced_outputs` keeps files by the same set, so chunking needs no
  change on either side.

### AV19 · Training 只读一份词表：`instruction-v3`

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

（2026-09-24 改写：词表从 `instruction-v2` 换成 `instruction-v3`，航向词按步读。）

`src/data/trainingSample.ts` 钉住并逐项核对：样本格式名 `aeroviz-training-sample-v7`（`instruction-v3` 的形状：
航向词是它被判的那几行上的航向带和逐行判定，截获转弯是它的起止行和判定；没有转弯区、平行四边形、保持漏斗、拆分的
几份和补出来的切入航向）、读法 `TRAINING_READING_RULE = "instruction-v3"`、规格 sha 全文 `TRAINING_SPEC_SHA256`、
六列的名字和顺序 `TRAINING_COLUMNS`（跑道、进近、航向、高度、下降角、速度，与 `instructions/words.COLUMNS` 相同，
列是按位置读的）、"不变" `TRAINING_UNCHANGED = -1`、标注器会写的发令原因 `TRAINING_WORD_KINDS`（`initial`、
`per-step`、`clear`、`target`、`step`、`angle`、`unspecified`；v2 的 `turn`、`turn-split`、`intercept` 按名字拒读）。
对不上就整份拒读并报出是哪一项，不做兼容分支。Python 一侧的对应常量（`data_pipe/labeller/training_files.py` 的
`SAMPLE_SCHEMA`、`INDEX_SCHEMA`、`KIND_READBACK`、`WORD_KINDS`，以及 `spec.READING_RULE`、`words.COLUMNS`、
`words.UNCHANGED`）由 `tests/test_instruction_training_export.py` 与 TypeScript 源码逐字比对。
（2026-09-25 起，Training 文件的结构、各导出器与后端共用的检查都在 `data_pipe/labeller/training_files.py`：不是 runner、不依赖 torch、
只抛 `ValueError`；四个导出器和后端的实时执行器都从这里导入。索引与叠加清单在写入前逐个机场确认"仍是本次运行开头读到的样子"，
任何一个被别的导出改过就一个都不写。）

**规格 sha 是 `145d6911e75b`**（2026-09-25）：`instruction-v3` 按运行日划分后在新训练集上重新测量的规格
（`instruction_language/v4_20260924`），现在的执行器代码只飞这份产物。按航班划分的 `v3_20260924`（`0b4ea75be36d`）上
导出的 `instruction_v3` 集合和它上面的叠加层因为规格 sha 不对被按名字拒读（`check-publication` 报出）；现行集合是
`instruction_v3_day_split`。测试的样本通过 import 跟着走。

格式名跟着文件的形状走（用户 2026-09-24 的规定）：样本或索引的字段一有增、删、改名，两边的格式名在同一次改动里
一起换新名字，盘上的集合重新导出；不为旧文件还能读、或"现在没人读错"而保留旧名字。样本格式名不对就整份拒读，
不看文件里是哪个词表——v6（`instruction-v2` 的转弯与保持段）以及更早的都按名字拒读。

`training/index.json` 的格式（`aeroviz-training-index-v1`）不随词表变，所有集合都列在里面，每一条写着自己的
`readingRule` 和 `vocabularySha256`。所以**面板不下载任何样本就知道哪个集合能读**（`trainingSetRefusal`），
别的词表的集合（`instruction_v1`、`instruction_v2` 等）列着、标 "refused"、选中时按名字说出原因，永远不会被下载。
`npm run check-publication` 把这类集合记为警告而不是错误：拒读是有意的，删不删是用户的决定。

词表换版本（新读法或新 sha）时界面会拒读新产物，这是读者在工作：同一次改动里更新钉住值、测试和
`docs/apps/frontend/36-2026-09-20-training-module.zh.md`。

### AV20 · Training 的界面不算包络

航向词的航向带与逐行判定、截获转弯、走廊、高度管子、速度的过渡与速度带，全部由
`python learning/run_ts.py instruction_training_export` 在 Python 里算好写进文件：来自
`learning/ts_transformer/instructions/display.py`，它只用 `envelope.py` 与 `labeller/*` 的公开函数
（航向词被判的行是 `envelope.heading_word_rows`，每一行在不在带里是 `envelope.heading_words_inside` 一行一行地问，
合计必须等于标注器的判定，否则导出停下；管子就是 `vocabulary.checks.tube_bounds`），不在标注器 sha
（`artefact.LABELLER_MODULES`）的范围里。每一个判定都是标注器的 `Reading.checks`。

前端只检查"账"：数组长度与行号、每步生效的词等于发令事件逐行往后填、每个包络对应它那一列的一个词、判定里的
计数等于它自己逐行标记的计数、航向带的第一行是这个词的行加上提前量、带的末行不超过下一个词的第一行和许可行、
带是这个词的目标 ± 词表的容差、截获转弯从许可行到截获行（`headingBandProblem`）。带到底在哪一行结束不在前端重算。
它不再算一遍包络——那会在一个屏幕上给出两个答案。导出器也会把每一架读过的航班用 `read_flight` 重读并与产物里存的
句子逐格比对，不同就停。

### AV21 · Training 的游标与高亮

游标（航班内的秒数，`useTrainingCursor`，AV28）由句子条、读数核对窗口和三维图层共用。游标和实时执行器的选择（`trainingPick`）
属于屏幕上这架航班——`trainingSelectionKey`：机场 / 集合 / 航班（航班键在同一机场的不同集合里会重复）——换航班、换集合都归零 /
清空；在换之前拿到的设置函数写不进新航班（2026-09-25，整模块审查：旧的选择会在换回来时被重新飞）。离开 Training 再回来则都
保留（AV28）。

**高亮的是选中的一个词，不是一步**（用户 2026-09-24）。`AppContext.trainingColumn` 是选中的词类（六列之一，或
没有），高亮的是这一列在游标处生效的那个词（`trainingWordAt`），别的列在同一步生效的词一概不亮——它们的起止
各不相同，一起亮就把没对齐的几段画成了"同一时刻"。

- 句子条：点一条带 = 选中它的列并把游标移到它的发令步；再点已选中的带 = 取消；点顶上的步号只移游标，列不变。
  选中的列名变黄。选中的词类在换航班时保留，游标不保留。
- 读数窗口：鼠标移过图只移游标；在图上点一下 = 选中这张图的列（航向图→航向，高度图→高度，地速图→速度）。
- 每类词亮什么（一个词对应它那一列的第几个包络，解析器核对过一一对应）：航向词→航向图上它自己的航向带，三维里
  它被判的那一段地面投影（截获之后也是它自己的，走廊属于许可）；进近的"许可"词→截获转弯、走廊及其中线、截获后的
  航道带；高度词→它的管子；跑道词→所指的跑道和延长中线；下降角词和速度词在三维里没有位置上的包络，只画生效段——
  读数窗口里下降角词亮它在高度图上的竖线，速度词亮它的过渡和速度带。
- 另外，这个词**生效的那几行**在航迹上画成黄色：三维、平面图，以及画它那个信号的那张图（航向→航向图，
  高度 / 下降角→高度图，速度→地速图）；三维在发令处加一个黄点和词名标签。航向词生效的几行（从它说出到下一个词）
  和它被判的几行（晚一个提前量）不是同一段，两者都画。
- 选中的包络：线（航向词的地面段、截获转弯）变黄；面（走廊、管子）保留本色加深、边线变黄。
- **其余的淡化**：选中一个词时，别的词的包络在三维里颜色透明度乘 0.3（`trainingEnvelopeEntities` 列出全部包络及其
  边线），在读数窗口里整体透明度 0.3；红色的出界行不淡化。
- 游标在同一个词里移动，三维什么都不重画（以该词的发令行为键）；换词只改材质和线宽、加减两个小实体，不重建
  其余几何，不动共享的 `viewer.clock`。游标从不移动相机（选航班时取景一次，见 AV22）。

### AV22 · Training 的三维与图表各用什么坐标

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- 三维：航迹用 `signals.altitudeHaeM`（椭球高）；高度管子是一面墙，沿飞机自己的地面航迹，上下沿为导出的
  `lowerHaeM` / `upperHaeM`；航向词被判的那几行、截获转弯的那几行、走廊、候选跑道和延长中线**贴地画**——它们只关于
  平面，词没有给它们高度，飘在任何高度都是编出来的。文件里其余高度都是几何 MSL，椭球高只在这三处，由导出器
  一次换好：MSL 加航班所落跑道的 `hae_minus_msl_m`（数据面减掉的同一个数，`training_files.runway_hae_minus_msl_m`；
  执行器回放、生成层和后端现飞的轨迹也加这个数）。2026-09-26 之前用 EGM96，没重导的旧集仍是旧值（差 −1.1 到 +2.8 m）。
- 航迹下面贴地画一条**地面投影**——贴地的东西只能对着它读，斜着看时空中的航迹和地面上的东西有视差；走廊另画一条
  **贴地边线**；每根管子另画**上下沿两条线**——±25 m 的墙在任何正常距离都缩成航迹下面的一条缝；**选中一架航班时
  相机取景一次**（`frameTrajectoryCamera`，框住航迹，留 1.5 倍余量，因为句子条和左栏遮住了画面的一部分），之后相机
  归用户。
- **开关**（`TrainingLayers`）：`headingBands`（航向词，默认开：航向图上的航向带，三维里被判的地面段，平面图 / 三维 /
  航向图上的出界行）、`corridor`（截获，默认开：截获转弯、走廊、截获后的航道带）、`vertical`（管子，速度图上的带也
  跟着它）、`candidates`（所有候选跑道）。三维右下角的图例（`TrainingLegend`）只列打开的开关。
- 读数窗口的高度图横轴是**水平飞过的距离**（平滑地速积分），因为管子就定义在这根轴上；游标经由行号在时间和
  距离之间换算。航向图画的是展开（不回绕）的航迹，航向带也在同一分支上（`targetOnTrackDeg`，导出器按带的第一行
  的航迹选分支）。
- 平面图按航迹、所指跑道入口、走廊和执行器的航迹取景并裁剪。

### AV23 · Training 的航向词：逐行判定的航向带

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

（2026-09-24 起，`instruction-v3`；原来的转弯区、平行四边形和保持漏斗随保持段读法一起删掉。）

- **一个航向词不约束位置**：它说的是"提前量（4 s）之后航迹在这个 5° 格子里"，所以它的包络是**一段时间上的一条航向带**：
  从它说出的那一行加提前量，到下一个航向词的那一行加提前量，每一行的平滑航迹都要在目标 ± 航向容差（4.5°）以内（按
  圆周差算）；不超过许可那一行（之后是截获转弯的事）。提前量把最后一两个词的行推到许可行或之后时，这个词**没有自己的行**，
  不画、不判（句子条头部写"no row of their own"）。
- **画法**：航向图上每个词一块矩形，横跨它被判的那几步，纵向是目标 ± 4.5°；有行在带外时边线是红的，那几行在平滑航迹上
  画红——航向图、平面图的航迹上、三维的地面投影上都画。观测航迹按构造全在带里（标注器就是按它读的），红色主要出现在执行器
  的回放上。
- **三维**：一个航向词没有平面上的区域，所以画它被判的那一段地面投影（航向带的颜色，每个词一个实体，选中变黄、其余淡化），
  出界的行再用红线盖在上面；执行器的回放打开时，它自己出界的行红色画在它的地面投影上。航向带本身（目标 ± 容差随时间）只在
  读数窗口的航向图上。
- **截获转弯**：从许可那一行到截获那一行，朝航道转；判定是单调、平均和最大转弯率、最大坡度（`checks["capture_turn"]`）。
  航向图上画成一段竖条（起止）和航道那条虚线，平面图和三维画成航迹 / 地面投影上的虚线段；判定不过时是红的。
- 这些行、带和逐行判定都是导出器用 `envelope.heading_word_rows` 与 `envelope.heading_words_inside` 算的，合计与标注器的
  判定核对过；前端不重算。

### AV24 · Training 的叠加层：执行器的回放与先验的预测，画在一个集合的航班上

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- **叠加层在集合旁边，不在集合里面。** 每个机场的 `training/overlays.json`（`aeroviz-training-overlays-v2`）列出叠加层：
  种类（`executor-replay` / `prior-prediction`）、画在哪个集合上（`base`）、文件位置
  （`training/<叠加层 id>/executor.json` 或 `prior.json`）。集合的索引 `index.json` 不动。写它们的是
  `learning/run_ts.py executor_training_export` 和 `prior_training_export`（ts 的 R13）。
- **绑定按内容，不按文件**（2026-09-28）：叠加层文件（`aeroviz-training-executor-v4` / `aeroviz-training-prior-v4`）
  自己写出它和所画集合共有的东西——集合 id、规格 sha、候选跑道 sha（`candidatesSha256`：跑道编号指向它）和机场坐标系
  （`airportFrame`），每架航班按集合的顺序一架一条；执行器的每条词与句子的词逐条对应（步、列、值），先验每架的步数等于
  句子的步数，画高度的叠加层每一行的 HAE − MSL 等于集合里这架航班的（`TRAINING_DATUM_TOLERANCE_M` = 0.02 m：两边各是
  两个写到 0.01 m 的高度之差），从集合的观测状态飞出的航迹第一点就是观测航迹那一行（执行器第 0 行，模型自己的句子第
  `firstPredictedRow` 行；位置差不超过写出的 1e-7°、高度 0.01 m；增强起点是挪过的，不比）。`trainingOverlays.ts` 逐项核对，对不上就整份拒读、说出是哪一项；`check-publication` 用同一个
  读取函数。**从不按集合文件的字节或写出时刻绑定**：集合用同样的航班重新导出，叠加层照读；航班、句子、规格、跑道、坐标系或
  高度基准有一样变了才拒读。导出时同样核对（`training_files.open_base_set`：候选跑道与坐标系是导出器自己产物的；
  `require_set_datum`：每架航班的高度基准）。执行器的格式 v2（2026-09-24，`instruction-v3`）：每个被判的航向词带上它在飞出航迹上的航向带和
  逐行判定（`heading`），每架被判的航班带上判决读到的飞出航迹（`judgedTrackDeg`：平滑、切到落地前，与 `track.trackDeg`
  同一分支，第 k 步就是 `track` 的第 k 个点，读取时核对）；动力学失败的航班没有这两样（判决读到了导出航迹有意不含的失败状态），
  词的状态与检查照旧。读取器要求：判决判过的每个航向词都带带子、别的词都不带；判定数 = 有判定的词数，离开航向词自己切入的
  那一个词若它的带也判过行则多数一次。v1 的航向判定是转弯与保持段，按名字拒读。
- **界面**（`useTrainingOverlays`）：面板的 Draw 里两个开关（有叠加层时默认开），没有就灰掉并写出生成它的命令；同一种
  有几个时给一个下拉，默认最后列出的；选中的那一个属于它所在的机场与集合（换了回到最后列出的，换回来恢复）。一个叠加层
  只下载一次，开关多少次都一样——除非下载失败（取不到或读不了）：那样把开关关掉再打开就重新下载。打开时把所选航班的那一条发布为 `trainingExecutor` / `trainingPrior`，与
  `trainingSelection` 分开，所以开关一个叠加层不会重新取景。执行器回放的门表、先验的读数表折叠在开关下面
  （`TrainingResults`），数字照抄产物。
- **执行器**（青色 `TRAINING_EXECUTOR_COLOR` #14b8a6，OKLab 与调色板里每种颜色的距离 ≥ 11.9）：句子条每条词左端一个点
  （青 = 在自己的包络里，红 = 出界，空心灰 = 不判 / 没说到 / 被同一步的后一条词取代；没有自己检查的词——跑道指针、
  下降角词、"未许可"、"未指定"——不画），悬停写出每项检查和原因；头部写结局、越过入口时的偏离和高度、词的合格数、
  evaluation 判定；航班列表每架下面一行结局与合格数；读数窗口平面图画它的航迹，三张图用虚线画它在**自己的时钟和自己
  飞过的路程**上的航向、高度、地速（它按自己的节奏飞，不和观测在时间上对齐，坐标轴放宽到能装下两者），航向图上还有它自己
  的航向带（青色边框，从它听到每个词的那一步加提前量算起），出界的行红色；三维画它的航迹（椭球高）、贴地的虚线投影、出界的
  行和终点标签。**执行器的词是按从它自己听到这条词的位置重新画的包络判的**，观测航班的包络不是它的。
- **先验**：头部写这架航班每步的负对数似然和 val 整体的；"Prior predictions" 窗口（`TrainingPriorWindow`）在游标处按列给出
  真值在这一步说了什么、先验给真值的概率、给"这一步说一个词"的概率、若说一个词最可能的几个词；下面每列一条带：说词的概率
  （列的颜色）、真值的概率（灰），真值在第 0 步之后说的每个词一根竖线——先验排第一的词就是它为青色，否则红色。**这是
  教师强制的读法**：每一步都看到真值句子在它之前的词，不是先验自己说出的句子。

### AV27 · Training 模块的代码结构（2026-09-25 整模块审查后）

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- **一个读取器**（`src/data/trainingReader.ts`：`Reader`、`Refusal`、`attempt`、`Parsed`、清单的骨架 `parseManifest`）读三种
  文件：集合与样本（`trainingSample.ts`）、叠加层（`trainingOverlays.ts`）、实时执行器的答复（`trainingAutopilot.ts`）。拒读
  的信息带字段路径（`sample.flights[3].signals.tS has 40 values, expected 41`）。镜像常量仍在原文件里（Python 测试按文件路径
  用正则读它们）。
- 共用的读法各写一次：航向带（`readHeadingBand`：样本的带**正好**结束在 `heading_word_rows` 算的那一行，回放与实时执行器的带
  **不超过**它们判决读到的飞出航迹）、一个词的判定（`readWordVerdict`、`readJudgedBand`）、越过入口（`readCrossing`）、出界的
  行（`outsideSpans`，读数窗口与三维共用）。执行器没飞的航班是它自己的类型（`TrainingExecutorUnflown`）。
- 各视图的措辞在 `src/data/trainingText.ts`（判决的结局、检查、越过入口、sha、时长），回放和实时执行器不再各说各的。
- 读数窗口 = 纯函数的模型（`training/readbackModel.ts`，所有比例尺与范围）+ 四张图 + 画图小件（`chartKit.tsx`）+ 与先验窗口共用
  的外壳（`TrainingWindow.tsx`）；图宽由 `useMeasuredWidth` 量。
- 三维：`src/scene/trainingEntities.ts`（实体 id、坐标展开、线与点的几种画法、`entityGroup`）；观测航班的场景一架航班只建一次，
  Draw 开关只改 `show`；回放与实时执行器在 `useTrainingExecutorLayers.ts`；三维回放的计算（倍数、位置、标签）在
  `trainingAutopilot.ts`，不用 Cesium 就能测。
- 实时执行器与叠加层的视图只在"属于屏幕上这架航班"时画（`autopilotOnScreen`、`overlayOnScreen`：机场、集合、航班都对上）。
- **只在提示里的说明也写成页面文字**：读数窗口的色样与两行说明、先验窗口的读法、三维图例的每一行，各有一个 ⓘ
  （`training/NotesToggle.tsx`：`aria-expanded` 的按钮，展开是一个 `role="note"` 的区块，列表用 `NotesList`），键盘能到、读屏能读；
  面板上每个 Draw 开关与叠加层的说明、先验读数表原来只在每行提示里的那些数，写在详情页上（AV33）。
- 集合与叠加层里的名字镜像（`TRAINING_STRATA` ↔ `labeller.readout.STRATA`，`TRAINING_PRIOR_RULES` ↔ `prior.readout.RULES`）
  由后端的 `MirrorTest` 逐字比对；样本的其余镜像由 `test_instruction_training_export.py` 钉住。

### AV28 · Training 的游标只让读它的组件重渲染；Training 的会话跨任务保留（2026-09-26）

- `useApp()` 把八个 context 一起展开，所以任何一个变了，所有调用它的组件（约 50 个）都重新渲染。游标在图上每次鼠标移动都变，
  所以它是**单独的一个 context**（`TrainingCursorContext`，只能用 `useTrainingCursor()` 读），`useApp` 不读它；读游标的只有
  `TrainingSentenceBar` 和 `useTrainingTrackLayer`。后者由**叶子组件** `src/components/TrainingScene.tsx`（什么也不渲染）调用，
  不在 `FlightApp` 里——放回外壳，每次悬停整个工作台就又跟着重渲染。`src/__tests__/App.test.tsx` 钉住这一点（移动游标时
  `FlightApp` 不重渲染），`AppContext.test.tsx` 钉住 `useApp` 的读者不重渲染。
- `WorkbenchLeftDock` 在进入 Training 时挂上 `TrainingPanel`（记下当时的机场），之后一直挂着，在别的任务里只加 `hidden`
  （`.training-panel[hidden] { display: none }`——面板自己的 `display: flex` 会盖过这个属性）。所以面板的会话——索引、集合、
  样本、航班、叠加层、实时执行器——跨任务保留，回来时什么也不重新下载。**会话只属于打开它的那个机场**：在别的任务里换了机场，
  面板就卸下（它的清理把选择与叠加层清空），回到原机场也不再挂上，下次进 Training 为当时的机场重新打开；在 Training 里换机场，
  面板按机场重新挂上（`key`）。否则隐藏的面板会在后台为每个打开过的机场下载 Training 文件（审查发现，样本还下载两次）。
  已发布的选择在别的任务里仍然在，所以**画 Training 的东西必须看 `mode`**：句子条与三维图层只在 `mode === "training"` 时画。
  回到 Training 时三维重建、相机再取景一次；飞完的实时答复按 `playedAt` 计时，直接画成落地后的样子。

### AV29 · 频繁变化的值各有自己的 context，`useApp` 不读（2026-09-25）

- `useApp()` 把 `AppContext.tsx` 的八个 context 一起展开，任何一个变了，约 50 个调用它的组件都重新渲染。所以**每次鼠标移动、每个
  瓦片、滑块的每一步都会变的值，各放进自己的 context，用自己的 hook 读**，`useApp` 不展开它们；写它们的 setter 仍在原来的
  context 里（setter 不变，写的一方不会因此重渲染）。现在有三个：Training 的游标（`useTrainingCursor`，AV28），本地地形预加载的
  瓦片计数（`useAirportLocalTerrainProgress`，只有 HUD 读；`AirportLocalTerrainState` 不再带计数，按阶段——加载、预加载、可用、
  出错——才写一次，`airportLocalTerrainPhaseState`；换机场时计数归零；加载地形的 hook 自己不存计数；HUD 的文字是纯函数
  `localTerrainLabel`），测距环的半径（`useRangeRingRadiusKm`，测距环图层与 Layers 抽屉的滑块读）。
- 读这类值的组件要么本身就是显示它的（句子条、HUD、抽屉），要么是什么也不渲染的叶子（`TrainingScene`）；**不要在 `FlightApp` 这样的
  外壳里读**。`AppContext.test.tsx` 对三者各钉住"变了只重渲染它的读者、不重渲染 `useApp` 的读者"，`App.test.tsx` 钉住外壳不跟着游标动。
- 实测（KSTL，浏览器）：HUD 从 Preload 0/41 逐个数到 36/41 再到 Active，整个界面不再跟着每个瓦片重渲染。

### AV30 · Training 的左栏停在句子条上面；航班列表占剩下的高度（2026-09-26）

- 句子条横跨整个宽度，原来左栏一直伸到底，下半截（Draw 的开关、叠加层）被它盖住。现在句子条用 `ResizeObserver` 量自己的高度，
  写到页面的根元素上（`--training-bar-height`，句子条卸下时删掉；2026-09-28 之前写在 `.workbench` 上，Cesium 的署名在
  工作台之外也要读它，AV36）；`index.css` 里
  `.workbench:has(> .training-sentence-bar) > .cesium-overlay-container` 的底边距是句子条离底的距离（`--training-bar-bottom`，
  8 px；2026-09-28 之前 36 px，给 Cesium 的时间轴让位）+ 句子条高 + 8 px，
  左右两侧的面板因此都在它上面结束；原来给 Cesium 时钟盘留的底边距（`left-overlay-panel-stack` 的 92 px）这时归零——那一块本来就被
  句子条盖着。
- 左栏里 `TrainingPanel` 是 `flex: 1 0 auto`（填满左栏、不比内容矮），航班列表 `flex: 1 1 0; min-height: 176px`：列表拿剩下的高度，
  最少约五个两行的条目（执行器回放打开时每条两行）或九个一行的；内容再多时整个左栏滚动，列表下面的开关不会被挤掉，也不会被句子条盖住。
- 在演示模式里句子条隐藏但仍挂着，变量留着；两侧面板那时也隐藏，没有影响。

### AV31 · Training 读模型自己说的句子：`prior-generation` 叠加层（2026-09-26）

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- 导出：`python learning/run_ts.py prior_generation_training_export`（ts R13）——先验说、执行器飞，和正式自由生成读数同一条路径
  （`prior_free_generation.speak_and_fly`）；每架航班 `--samples` 个样本；只飞自己机型有动力学的航班。文件
  `training/<叠加层 id>/generation.json`，格式 `aeroviz-training-generation-v4`（Python `SCHEMA` 与 `TRAINING_GENERATION_SCHEMA`
  由 `test_training_overlays.py` 逐字比对），清单里的种类 `prior-generation`（不认识的种类只拒这一条）；与集合的绑定同 AV24。
- 每个样本：事件（行、列、值，行是航班自己的步号，从 `firstPredictedRow` = 8 起、第一步六列都说）、结局、结束时刻、越过入口
  （只随 `TRAINING_CROSSING_OUTCOMES` = `judge.CROSSINGS` 出现）、首末跑道、换跑道与复飞词数、结束时是否许可、屏蔽拿掉的概率
  （按列名的记录，列只能是六列之一——不镜像哪几列被屏蔽，后训练在加高度列的屏蔽）、航迹（航班自己的时钟，每点一步、最后一点
  可以不满一步，到结束时刻；动力学失败的早一个周期；MSL 与椭球高）。换跑道次数、复飞词数、结束时是否许可要和词对得上。读取器
  逐项核对这些账，对不上整份拒读（`trainingGeneration.test.ts`）。词写到执行器停下处，可能在结束时刻之后（越过入口没截获、失速
  截断）：照正式读数的数法写出，句子条把多说了一整步以上的那段涂暗。正式读数分这个机场与全部机场两份（`readout.prior.here/all`）。
- 读哪一句是 `AppContext.trainingSource`（null = 真值；或 `{overlayId, sample}`），只在句子条的标签页上选（左栏的 Sentences read 已删，2026-09-27）；换航班
  保留。`generationOnScreen` 找出屏幕上这架航班的那个样本；模型不飞这架航班时回到真值。**真值总是画**，模型的东西只在读它时画。
- 区分靠框不靠带：模型的带和真值的一样平涂（斜线 + 虚线边框让看板太乱，用户 2026-09-26），句子条边框、各行左边的竖色条
  （`training-sentence-model-strip`）、标签页、样本小块是模型的颜色；前 8 步淡灰底 "observed"，每行底边白色短竖线是真值在这一列
  说词的地方；模型航班结束的实线下面，时间轴上用模型的颜色写出结束时刻（`training-sentence-model-end`，总是写；离它太近的刻度
  让开，写在轴末端时右对齐）。颜色按模型的名字给（AV32），配色校验的数写在 `trainingWordColors.ts`。
- 三维（`useTrainingGenerationLayers`）：读的样本实线、贴地虚线、结束标签、它说航向词和许可的点（模型的颜色）；其余样本细线
  半透明（`TRAINING_OTHER_SAMPLE_ALPHA`）。选中的词画在模型飞出的航迹上，真值的包络不淡化（`useTrainingTrackLayer` 读模型时不画
  真值的选中）。
- 模型的许可与复飞用集合进近词表里的 "cleared" / "go-around"（`TRAINING_APPROACH_CLEARED` / `TRAINING_APPROACH_GO_AROUND`，
  导出器 `APPROACH_NAMES` 的镜像，`test_instruction_training_export.py` 钉住；样本读取器拒绝没有它们的词表）。
- 换模型从第 1 个样本开始；模型不飞的航班画真值连同真值的整个头部；Read-back / Prior 两个窗口读真值，只在读真值时给出。
  ▶ Fly 两边都有：模型的词交给实时执行器飞（AV26 "模型的词"），模型航班结束之后说的词灰着。
  左栏只留当前集合的模型下载，读不了的有 Retry（`useGenerationOverlays`）。

### AV32 · 模型按名字认：base / landing / augmented 加轮次，句子条上可以在各轮之间切换（2026-09-26）

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- 用户 2026-09-26：Training 里只能在 base 和"后训练"之间切换，多轮后训练的各个模型分不开。先验的模型名字是用户定的
  （后训练设计开头的表）：**base**（只用数据训练）、**landing**（base 按落地奖励后训练，第一阶段）、**augmented**（landing
  在增广起点上再后训练，第二阶段）；某一轮写成 "augmented r3"。之后加了 **traffic**（多机 M4，一个场景里由模型指挥一架，
  用户 2026-09-30）和 **window**（M4 在窗口里训练，窗口里每一架都由模型指挥，用户 2026-10-01；颜色深绿 `#009437`）。
- 导出器不再收 `--label`，名字从检查点的配置读出（`model_identity`）：没有 `fine_tuning` 就是 base；有的话，按训练它的方法
  （`fine_tuning.schema` 去掉版本号 `-vN`，`METHOD_MODELS`）给名字，同一方法的各版本是同一个模型（采纳的 landing 第 1 轮是 v1 写的）；
  没有名字的方法拒绝，新阶段的名字先和用户商定。载荷的 `model` 块：`name`、`round`（base 为 null）、`run`（放各轮的目录，
  base 是它自己的目录）、检查点 sha256、变体、训练时的提交、`fineTuning`（方法的 schema、起步模型的路径 `from`，以及
  起步模型的名字和轮次 `fromName` / `fromRound`——从起步模型自己的 `config.json` 读，在这一轮所在的 outputs 树里读，因为各轮是在
  工作树里跑的）。默认叠加层 id `generation_<名字>[_rNN]_<检查点 sha256 前 8 位>`。格式因此升到 v2，v1 按名字拒读。
- 读取器要求三者一致：base ⇔ 没有轮次 ⇔ 没有 `fineTuning`；起步模型是 base ⇔ 它没有轮次；`run` 必须在 `…/prior/` 下。名字的
  列表 `TRAINING_MODEL_NAMES` 是导出器 `MODEL_NAMES` 的镜像，`model` 块的字段与 `model_block` 的输出逐个比对
  （都在 `test_training_overlays.py`）。
- **分组只有一处**：`trainingModelGroups`。按名字的训练顺序（base、landing、augmented），再按 run，一个 run 的各轮按轮次排。
  同一个名字有两个 run（例如第二阶段停掉重跑过）时，每组都写上 run——写它的实验目录（"augmented r1 · v3_stage2_clip_20260926"），
  两个 run 同在一个实验目录里（不同种子）时写全（"…/aug_s1337"）；同一个
  run 的同一轮导出了两次（同一个检查点换了导出设置），各自单成一组，用叠加层 id 区分——不会出现两个一样的 "r3"。句子条、左栏、
  结果表、图例都用它给的 `title` / `memberLabel`，不自己拼名字。
- 句子条：每个模型一个标签页；正在读的模型发布了不止一轮时，标签页旁边是它的各轮 "r1 r2 …"，提示里写这一轮全称和这架航班上它的
  样本落地了几个。换轮次**保留样本号**，同一架航班可以一轮一轮地比；标签页回到这个模型上次读的那一轮，
  没读过的从第一轮开始、从第 1 个样本开始。结果表按同样的顺序和名字。
- 颜色按名字（`TRAINING_MODEL_COLOR`）：base 品红 `#d946ef`、landing 黄绿 `#a3e635`、augmented 树莓红 `#b82e7a`——配色校验器在
  这套配色里能找到的最好的一个：和 Training 的每种颜色 OKLab 色差正常视觉 ≥ 17.7（最近的是实时执行器的出界红，离 base 18.5），
  模拟色盲 ≥ 11.6；但对比度只有 3.3:1，所以只用在线、色块、边框和时间轴上的结束时刻（用户要这个时刻用模型的颜色写），名字和数字
  用正文颜色，旁边放色块。同一模型的各轮同色，轮次用文字说。
- **模型按它训练时的屏蔽说话**：词表规则总是开着；程序屏蔽是模型自己的（`procedure_masks.json`：base、landing 无，augmented
  `procedure-altitudes-v2`）。带程序高度的句子在飞到下滑道下边界以下的那一步截停，结局 `below_glidepath`（`TRAINING_FREE_OUTCOMES`
  = 判决的结局 + 它，`prior_free_generation.FREE_OUTCOMES` 的镜像），航迹到那一步结束、没有越过入口；读取器只在叠加层的
  `generation.procedureMasks` 含 `procedure-altitudes-v2`（`TRAINING_PROCEDURE_ALTITUDES`）时接受这个结局。实时执行器重飞时带回
  这几套屏蔽和数据摘要，后端核对后在同一步截停（AV26）。导出器拒绝在程序屏蔽下画的正式读数，结果表的说明写明这一点；修法见仓库
  `notes/code-health-followups.md`（2026-09-26）。

### AV33 · Training 的详情页：左栏不再展开长内容（2026-09-27）

- 用户（2026-09-27）："左边栏的详情……展开后都挤在左边栏里 根本没法读 可以单独设计一个详情页"。原来标题旁的 ⓘ 在左栏里展开
  模块说明、每个开关的说明、词表的各项数值；最下面三个 `<details>` 在左栏里展开回放门表、先验读数表、模型句子的落地表——
  左栏只有 220–280 px 宽，表格挤成一团。
- 现在：`src/components/training/TrainingDetails.tsx` 是一个**模态**的详情页（经 portal 挂到 `document.body`，AV7；背景变暗），
  左边一列分节标签（What this view shows · Vocabulary · The models' own sentences · The executor's replay gate · The prior's
  readout），右边是选中那一节，单独滚动。没有内容的节照样列出、灰掉，写明原因——先看叠加层清单（loading … / the overlays
  manifest cannot be read / none published for this set，清单拒了条目时后面写拒了几条），再看开关与下载
  （switch on … under Draw / loading … / cannot be read）。打开时 `document.body` 下它以外的元素都设 `inert`（Tab 出不去）；Esc
  （焦点在哪都行）、右上角 ×、点背景（左键）关闭，焦点回到打开它的那个按钮——按钮由面板传进来，因为 Safari 点按钮不给它焦点；
  面板被隐藏（切到别的任务）时详情页关掉，回来不会自己再开。↑↓ 在有内容的节之间移动。
- （2026-11-15 起由 AV68 取代：标题旁的 ⓘ 改为通用名词解释，详情页只从集的 "Landed" 一行和句子栏注释打开。）
- 左栏：标题旁一个 **ⓘ**（aria-label "Training details"，与模块里别处的 ⓘ 一致，2026-09-27 由 "Details" 按钮改来）打开第一节；Draw 下面每个读数一行——名字加结论（如 "Replay gate  val · spec 0d6a68a92c6f"、
  "Models' sentences  base 86% · landing r1 98% · …"），装不下时省略号，全文在提示里——点它打开详情页的那一节。左栏里不再有表格。
- 各表按宽页重排（`TrainingResults.tsx`）：表头大写小字、行间细线、数字右对齐等宽数字、合计行加底色；门表的 ✓ / ✗ 用绿 / 红，
  放在份额旁边；先验的似然表里每行三者中最低的加粗；**原来只在每行提示里的先验读数**（第一个预测步的第一名命中率、换词步数、
  换词处说词的概率、第一名 / 前五名命中率、不该说时说词的比例）成了自己的一张表；第一个预测步的跑道单独一张表；模型句子的落地表
  每个模型一组行（有正式读数时才出现 "sentences of" 一列，否则每行都是 "this set"），份额后面淡色写 "of N"；每个模型怎么抽样、
  怎么飞：所有模型相同的字段（每架样本数、温度、种子、执行器规格、时限、正式读数）在表上面写一次，不同的字段（run、从哪个模型
  后训练、程序屏蔽）是表的列。数都与原来相同，只是摆法变了。

### AV34 · 滚动条全局统一一种样式（2026-09-27）

- 用户（2026-09-27）：Training 左栏内外两个滚动条是浏览器默认样式，和配色不搭，"最好是全局性质的修改"。现在 `index.css` 开头
  一处定义所有滚动区的滚动条：`:root` 上的 `--scrollbar-size`（10 px）、`--scrollbar-thumb`（应用的蓝 `#7eb8f7`，28 %）、
  `--scrollbar-thumb-hover`（青 `#67e8f9`，55 %）、`--scrollbar-track`（透明）；Chromium / Safari 用 `::-webkit-scrollbar*`
  画内缩的圆头细条（透明边 3 px，悬停时 2 px）、不要箭头按钮；Firefox 只有标准属性（`scrollbar-width: thin` + `scrollbar-color`），
  放在 `@supports not selector(::-webkit-scrollbar)` 里——Chromium 121 起标准属性一设就压过 `::-webkit-scrollbar*`，不能两者都给它。
- **组件不再各自写滚动条样式**；要不同的只改这几个变量。原来唯一的一处（程序详情页的侧栏）已删掉。整个应用都是深色表面，所以
  只有一套颜色。

### AV35 · 增强起点上的模型句子：`prior-generation-augmented` 叠加层（2026-09-27）

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- 用户（2026-09-27）：前端 40 架都是真实 val 航班，想看模型从第二阶段后训练用的**增强起点**怎么飞。导出器
  `prior_generation_training_export --augment-seed 1337`（ts R13）写另一种叠加层：种类 `prior-generation-augmented`，格式
  `aeroviz-training-augmented-generation-v2`（与集合的绑定同 AV24，增强后的第 0–7 行也核对高度基准）。每架航班多 `augmentDraws`、`augmentation`（转角、抬高、速度倍数）、
  `observed`（增强后的第 0–7 行）；同一个种子下每个模型的增强起点相同；没有正式读数。设计：文档 36 §2.8、§4.10。
- 读取器（`parseAugmentedStart`）核对：抽了几次在 1–`tries` 之间且只有自己动力学的航班才抽；有增强 ⇔ 飞了 ⇔ 有 `observed`；
  增强在上下限以内；`observed` 正好 `firstPredictedRow` 个点、从 0 起每点一步；一架航班的样本都从同一个起点起飞。
- 界面：句子条头部 `Real start | Augmented start`（只在发布了增强起点时出现），两边各自一组模型标签页（`trainingModelGroups`
  按起点分开调用，名字不串）；读增强起点的样本时没有 Truth 标签页、不画真值的发令短竖线和观测结束虚线，灰底写 "observed,
  moved"，样本小块写增强量；▶ Fly 照样能用：请求带上增强量，后端按 `augment_state` 挪执行器的起点（`fly.moved_inputs`，
  与第二阶段的 `augmented_inputs` 逐位相同）、按 `augment_signals` 挪观测行、时限 ×2，飞出来就是那个样本（导出的增强量
  取整到 0.0001° 时差约 2 cm，此后导出不取整）；详情页的模型一节多一张表；三维把增强后的前 8 行用模型颜色虚线画出，接到样本航迹起点。

### AV36 · Training 藏起 Cesium 的时钟；句子条贴底；下降角一行叫 Descent；实时执行器的小游标（2026-09-28）

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- 用户（2026-09-28）：Training 里 Cesium 的控制台（时钟盘、时间轴）不起作用，藏起来让句子条沉底。Training 不载 CZML，句子条
  有自己的时间，`viewer.clock` 属于 Evaluation 的回放。`WorkbenchShell` 按 `mode` 给 `body` 加 `workbench-training-active`，
  `index.css` 把时钟盘、时间轴和全屏按钮设成 `visibility: hidden`，再 `viewer.forceResize()`：Cesium 排版时只看 `visibility`
  （`display: none` 它看不出，演示模式用的就是那种，署名不动），所以署名随之排到最底下；回到别的模式时同一个 effect 再强制排一次，
  时间轴重新排好。浏览器核对：Observe 的时钟盘、时间轴、全屏按钮照旧，Training 里都不见。
- 句子条离底 `--training-bar-bottom`（8 px，同左栏离顶栏的距离，定义在 `:root`）。Cesium 的署名（ion 标志与 "Data attribution"）
  必须看得见，而它们会落在句子条下面：Training 里用 `!important` 盖过 Cesium 每次排版写在行内的位置，放到句子条上方 4 px、左栏
  右边（`calc(16px + var(--overlay-left-width) + 16px)`）；为此 `--training-bar-height`（AV30）写到根元素上，
  `--overlay-left-width` 从 `.cesium-overlay-container` 挪到 `:root`（其余读它的地方都在根元素之下，值不变）。没选航班时没有
  句子条，署名离底 12 px。
- 下降角一行（`TRAINING_COLUMN_LABEL.angle`）的行名从 "Angle" 改成 "Descent"（用户：含糊），详情页词表的那一行也一样；带上的字
  （`trainingBandLabel`）写成 "编号: 标称角"——"1: 0.92°"（类名去掉开头的 "descent "，行名已经说了），爬升 "climb: -1.32°"，平飞
  "level"；带的提示、三维标签、读数与先验窗口仍用完整的词（`trainingWordLabel`）。
- 实时执行器在飞的时候（文档 36 §4.7），句子条上它飞的那个词所在的行有一根带白边的短竖条（`AutopilotCursor`），颜色同飞出的线：后端还
  在算时停在这个词说出的那一步、一闪一闪（`prefers-reduced-motion` 时不闪）；答复到了就与三维里的飞机一起走——两边读同一个时钟
  `autopilotPlaybackS(track, playedAt, now)`（实际时间 × 倍数，飞完停在段尾），过了听到下一个同列词的那一点（尾巴）变淡 0.45，
  飞完停在段尾；再飞一次（↻ Fly again）的新答复带新的 `playedAt`，它从头再走。它自己用 `requestAnimationFrame` 改自己的 `transform`，句子条不因它
  每帧重画（AV29）；飞完就停掉循环，轴的宽度或长度变了在绘制之前重新放。浏览器核对（KRDU AAL557）：真值的 heading 170°（64 s，×8）
  与 base 模型第 1 个样本的 heading 225°（74 s）——游标与三维标签的"已飞"同步，停在尾巴末端、变淡。

### AV37 · 执行器回放对一架航班的判定：三种颜色；出问题时句子条头部一个小块（2026-09-28）

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- 用户（2026-09-28，看 KRDU SWA4462 的 "landed · 43/45" 为什么是红的）：落地了、45 个判了的词里 2 个出界，和没落地用同一种
  红色分不开。现在一个规则、一处定义（`replayVerdict`，`data/trainingOverlays.ts`，挨着 `executorWordCounts`）：**clean**——落地、
  判的词全在包络里；**flawed**——落地，但有词出界，或者标注器的门拒了它的航迹（那样一个词也不判，不能算干净）；**not landed**。
  出界的词数用回放门自己的计数（判的 − 包络内），与航班列表的 "43/45" 一致——门把"留给截获的航向词"算两次（`countedTwice`，
  AV24），按词的判定数会少一个。颜色表 `TRAINING_REPLAY_COLOR`（`utils/trainingWordColors.ts`，调色板里只有颜色、没有判定）：
  clean 用回放的青、not landed 用出界红、flawed 用琥珀 `#f59e0b`（OKLab ΔE 在句子条底色上离出界红 14.6、色觉异常下 ≥ 8.6，离青
  24.9，离选中的黄 11.2，对比度 8.6:1；离截获转弯的橙只有 4.2，那个颜色只画在图和三维里、不做文字）。
- 航班列表那一行（`ExecutorTag`）用这个颜色，提示里写出三种颜色的含义；详情页 Draw 一节多一条 "Executor replay"，三个色样
  与同样的说明。
- 句子条头部：读真值、回放飞了这架航班、且不是 clean 时，跑道之后多一个小块，字越少越好（`replayIssueText`，`data/trainingText.ts`）：
  "Replay · 2 words out"、"Replay · timed out · 1 word out"、"Replay · track refused"，颜色同上；出界的词逐个
  （"heading 095° at step 164"，被算两次且两项都没过的那个写 "counted twice: its band and the intercept"，名字加起来就是出界数；
  `replayOutsideWords`）写在它的提示里，也接在 ⓘ 说明里回放那一句之后。clean 时不出现——2026-09-27 删掉的回放小块（"冗余"）是一直
  在的那种，这个只在出问题时出现。
- 审查（opus，2026-09-29）：没有必须改的；按它改了——判定合成一处（原来颜色和文字各推一遍）、出界数改用门的计数并标出算两次的词、
  被拒的航迹不再算干净、头部注释补上这个小块。浏览器（5176）：KRDU 列表里 "landed · 43/45" 等为琥珀、"landed · 5/5" 等为青；
  SWA4462 头部 "Replay · 2 words out"。

### AV38 · 左栏的 "Autopilot (live)" 一栏删掉；点色块总是直接飞（2026-09-29）

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- 用户（2026-09-29）："左边栏里 AUTOPILOT (LIVE) 这个面板中的信息也是多余的 把这块儿也删了……删干净，包括相关测试"。删掉的：
  面板的这一栏（开关 "Fly on band click" 与结果卡 `TrainingAutopilotCard`：词与步数、判定、尾巴的说明、模拟飞行与计算两个时间、
  检查项、Details 里的计算分项 / 规格与代码 sha / 词钟、模型词与导出样本的逐点核对、"Replay in 3D"、没飞成时的 "Fly again"），
  以及只为它存在的：`AppContext` 的 `replayTrainingAutopilot`、`trainingAutopilotAuto` / `setTrainingAutopilotAuto`，
  `trainingAutopilot.autopilotSampleGap`，答复视图的 `roundTripS`（浏览器往返时间），`trainingText.formatUtc`，详情页 "What each
  switch draws" 里的 "Fly on band click" 一条，`index.css` 里结果卡的样式，`ProblemBox` 的 `children`（只有结果卡的 "Fly again" 用），
  测试夹具 `onSampleLine`，以及它们的测试；`requestSource` 与夹具的 `mockGeneratedPoint` 只剩文件内使用，不再导出。
- 留下的：句子条头部那一行（`TrainingAutopilotStatus`，从 `TrainingAutopilotCard.tsx` 挪到自己的文件，测试同样挪到
  `TrainingAutopilotStatus.test.tsx`；时间写法的测试挪到 `trainingText.test.ts`）、小游标（AV36）、三维与读数核对窗口。点色块总是
  直接飞（原来开关默认就开）；没飞成时按 ↻ Fly again 再飞（再点一次选中的色块是取消选中，不是再飞）。答复的格式（`aeroviz-training-autopilot-segment-v7`，含
  `timing` 各项、规格与代码 sha）不变，读取器照样逐项核对——那是与后端的约定，不是界面。原来的 3D "Replay in 3D" 测试改成同一个
  词的再飞一次（↻ Fly again 的路径：先 flying 再 ready）：后端在飞的那段时间里三维不画上一次的答复（原来的 "Replay in 3D" 不请求，
  一直画着——这是删掉它之后唯一的行为差别），新答复到了照样飞出来，落地时画的撤掉、不重复添加。审查（opus，2026-09-29）：没有必须
  改的；留下的注释、`ProblemBox` 的 `children`、两个只剩文件内使用的导出、AV38 里"再点一次"的说法（点选中的色块是取消选中）、
  两个没走 flying 这一步的测试，都已改。

### AV39 · 多机模式：窗口集合与窗口里的模型句子（2026-09-30）

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- 用户（2026-09-30）要在 Training 里看多机：同一机场 20 分钟的一个**窗口**，模型同时指挥这段时间进场、有句子的几架，其余照记录
  回放。方案用户审过（设计与定下的事在 `36-2026-09-20-training-module.zh.md` §2.9、§4.11）。数据由 ts `window_training_export`
  写：集合 `traffic.json`（`aeroviz-training-traffic-v1`，种类 `traffic-windows`，与模型无关：指挥的飞机就是普通的集合航班，另有
  每个窗口的其他飞机与"记录里的样子"）和每个模型一份叠加层 `window_generation.json`（`aeroviz-training-window-generation-v1`，
  种类 `window-generation`：每个窗口每个样本里每架的句子、目视与 IFR 两种读法下的失去间隔、落地）。
- **结构：一个场景层，加一架焦点飞机。** 窗口里被指挥的一架就是一架普通航班，模型对它说的就是一句普通的模型句子，所以句子条、
  读数窗口、单机的三维图层原样使用。共用代码推广了四处，没有加分支：
  - 游标存在选中项的时钟上（`TrainingSelection.clock = {scope, offsetS}`，`AppContext`：`trainingCursorS` 是这架自己的时间，
    `trainingSceneS` 是时钟的时间）；单机时时钟就是这架航班、偏移 0，与原来逐位相同；窗口时时钟是整个窗口，换一架时刻不变。
  - 模型叠加层拆出头部 `TrainingGenerationHead`（`readGenerationHead`、`readSaidWords`），窗口叠加层用 `windowGenerationView`
    投影成原来的视图。
  - 样本读取拆出集合头部 `readSetHead`。
  - 左栏拆成 `TrainingFlightSession` 与 `TrainingWindowSession`（共用 `PanelParts`）。
- **模式由集合的种类决定**（`data/trainingSets.ts`：`parseTrainingSet` 按种类打开，`TRAINING_OVERLAYS_OVER` 规定每种叠加层只画在
  哪种集合上，`parseOverlayOver`；`check-publication` 走同一个门）。
- **前端不判间隔、不排落地**：失去间隔段、被结束、落地都是导出器的判定器给的；读取器只核对账：点名的飞机在窗口里；被判定器结束的
  飞机，它的句子写 `lost_separation`，结束时刻等于目视读法里结束它的那一刻、同一个对象；落地正好是自己的结局为落地的那几架，按先后。
- **窗口里的飞机不现飞**（`TrainingSelection.liveExecutor` 为 false）：后端只打开读回集合，句子条不给 Fly 按钮，实时执行器的钩子
  什么也不问。
- 句子条上方的**窗口时间条**（`TrainingTrafficStrip.tsx`）：横轴是场景时间，跨度取被指挥的飞机（记录与当前读的句子），每架指挥的
  飞机一行、其他飞机合成一行；失去间隔在牵涉的指挥飞机行上画红段（IFR 每段描边、目视实心画在上面），两架都被指挥时连一条竖线；
  焦点那一段括起来。在图上按下或拖动移动场景时间；**按下**一行（飞机条或呼号）换焦点——按在图上会捕获指针，之后的点击到不了那一行，
  按在呼号上不动时间；▶ 按 1× / 10× / 30× 播放（每 50 ms 推进一次，计时器只随"在放、速度"重建；每个窗口一条新的时间条）。
- **游标在不在这架飞机上是一个判断**（`cursorOnFlight`）：单机时总在（越过轴的末端照旧夹住）；窗口时只在这架的轴上——之外时句子条、
  读数与先验窗口、三维都不画游标、不亮游标处的词，读数写 "outside this aircraft"。
- 左栏按集合的**种类**各留一个会话（`TrainingFlightSession` / `TrainingWindowSession`），同种集合加载时不卸下：开关与每个集合选中的叠加层
  切回时恢复。
- **三维**（`useTrainingTrafficLayer.ts`，由 `useTrainingTrackLayer` 调用，读游标，只在叶子组件里）：每架飞机按它的**角色**画
  （`TrainingAircraftRole`：`onScreen` / `commanded` / `replayed` / `background`，一张表 `ROLE_DRAW`；用户 2026-09-30：分不出哪条
  是正被控制的）。焦点（句子条读的那架）的航迹由单机图层画，游标处一个大白点、外圈是选中项的黄色，呼号 "▶ …" 写在黄色底块上
  （`TRAINING_ON_SCREEN_COLOR`，与时间条上框住焦点那一段的黄色相同；不用当前读法的颜色——记录的近白色、landing 的青柠色上，白圈
  与白字看不见，审查指出）；**被指挥的是一个集合**（以后多架同时现飞，只是这个集合里放更多，没有地方假定只有一架）：航迹 2.5 px 不透明、点与呼号用
  当前读法的颜色（模型色，记录时观测航迹的近白色）；回放的石板灰 1.2 px、透明 0.6，背景的更暗更淡（`TRAINING_OTHER_AIRCRAFT_ALPHA`）。
  正处在失去间隔里的一对连红线并标"最近 / 要求"米数（目视实线，只有 IFR 有的虚线），被结束处一个固定的大红叉。时间条上焦点那一行
  的呼号前也有 ▶；图例在窗口时多五行（焦点、被指挥——窗口只有一架被指挥时不列、回放、背景、失去间隔）。"被指挥的飞机用什么颜色"
  只有一处：`trainingWindowReadingColour(windowReading(…))`，时间条、三维、图例都用它。**取景**：一个时钟取景
  一次——单机是这架航班，窗口是整个窗口的全部航迹，换一架不再取景。
- 颜色：模型 `traffic`（M4，用户 2026-09-30 定名）天蓝 `#2b93ee`（用户同日嫌原来的橄榄金 `#9c8116` 不清新，换掉；对已有颜色
  OKLab ΔE ≥ 11.5，最近是航向带的蓝，对底色 5.8:1）；窗口判定三色沿用回放的青 / 琥珀 / 红（`TRAINING_WINDOW_VERDICT_COLOR`）；
  其他飞机 `TRAINING_OTHER_AIRCRAFT_COLOR`；失去间隔与被结束用失败大红（AV40）。

### AV40 · 失败一律大红；SVG 文字的颜色写在 style 里（2026-09-30）

- 用户（2026-09-30）：降落失败的航迹，看板上的粉红虚线不够醒目，换大红。**一个失败色** `TRAINING_FAILURE_COLOR = #ff2d2d`
  （`trainingWordColors.ts`；对底色 5.0:1）：实时执行器飞出包络的整段（`TRAINING_AUTOPILOT_OUTSIDE_COLOR` 就是它）、句子条上模型
  航班**没落地**时的结束线（3.5 px，落地的仍是模型色 2 px）与轴下的时刻、样本小块的文字、失去间隔（`TRAINING_LOSS_COLOR`，时间条
  上目视实心不透明 0.85、IFR 3–2 虚线，线宽 1.5）、被结束的 ✕（时间条上 14 px、黑描边、画在失去间隔段之上；三维 26 px）。逐行的
  "包络之外"仍是浅红 `TRAINING_OUTSIDE_COLOR`。
- **坑：SVG 元素上的 `fill` 属性会被样式表里的 `fill` 盖掉**（属性的优先级低于任何 CSS 规则）。时间条的 ✕ 原来被
  `.training-traffic-row text { fill: … }` 盖成灰色，句子条轴下模型航班的结束时刻被 `.training-sentence-tick` 盖成灰色——都从来没
  显示成设计的颜色。颜色随数据变的 SVG 文字写 `style={{ fill }}`，或让样式表的规则只选不带颜色的那几个元素（时间条的呼号现在是
  `.training-traffic-callsign`）。

### AV25 · Experiments 里的执行器回放：横轴模式 `sentence`

- 根目录的发布器 `--executor-replay` 把执行器的 val 回放记录（和 ts 预测同一个记录契约）发布成 Experiments 类别，每个机场
  一个（`experiment_executor_v2_20260924_2674ab8c71a9_val`），挂在 `intents.json` 的 `executor_val_replay_20260924` 下。
- 这些记录的 `horizon_mode` 是 `sentence`（飞完整句话），比较 CZML 的生成器把它写进类别的 `experiment.horizonMode`；前端的
  `EXPERIMENT_HORIZON_MODES` 在 `config.HORIZON_MODES` 之后加上它（`test_frontend_mirrors.py` 钉住，与
  `executor_replay.HORIZON` 比对）。不加的话，一个这样的类别就会让整个机场的选择器变空（AV6）。所以**先合并这个镜像，
  再发布**：正在运行的前端还不认 `sentence` 时发布，它的选择器立刻变空。
- 类别里是这个机场全部被飞的航班，自己机型动力学和 A320 替代动力学两组都在；标签写出两组各多少架，参数表写出规格 sha
  和每个参数。第一个周期就动力学失败的航班没有记录，不在类别里（参数表写出有几架）。

### AV26 · Training 的实时执行器：选中一个词，后端现飞它的一段

（2026-10-04：本条所述已被 AV45 取代——阶段 A 的 Training 视图读 `instruction-v6`，只有五列、没有叠加层、模型句子、窗口集合和增强起点。）

- 用途是验证执行器，所以**每次选中都现飞**：`POST /autopilot/segment`（`apps/aeroviz_backend/autopilot_segment/` 包：`segment`、
  `verdict`、`fly`、`payload`、`backend`、`errors`），不读执行器的
  正式回放，也不读叠加层。**飞的是单条执行器**（`single.py`，2026-09-27，用户要求）：执行器一个周期的计算照 torch 执行器逐个
  表达式写成一架航班的纯 Python 浮点数——200 个周期约 9 ms，原来 torch 执行器一次一架约 0.55 s。一致按结果核对（逐位相同做不到：
  torch 的 atan2、hypot 同一架航班批量飞和单独飞就差最后一位）：`test_single_executor.py` 的合成航班与 `check_single` 对训练视图全部
  航班的每个词段，结局、每个词的判定、越过入口相同，状态只差舍入。它不进执行器规格的源码指纹，而是钉住它照写的代码
  （`MIRRORED_SOURCE_SHA256`：执行器规格的文件加它照写的动力学模块，按 `spec.logic` 算），后端选规格时核对，对不上就拒绝飞。
  按 `executor.fly` 的方式一个周期一个周期地飞（`fly_until`），在词钟把一个开始一步的周期放到段尾之前停下，段尾之后
  什么也不飞。
- 启动：选中一个词后按句子条头部的 **▶ Fly**（飞完变 **↻ Fly again**，同一选择的新一次尝试），或直接点色块（2026-09-29 起总是
  如此：面板的 "Autopilot (live)" 一栏连同开关 "Fly on band click" 删掉，AV38）；只有点击才请求（`trainingPick`），游标不触发，
  图表悬停会移动游标。
- **模型的词**（句子条读模型的样本时）：请求带上这句话（`sentence`：`overlayId`、`sample`、`firstRow`、`rows`、`events`，
  `trainingAutopilotRequest` 从屏幕上的样本取，`useTrainingAutopilot`），后端把整句从观测飞机在 `firstRow` 的状态照自由生成的
  飞法重飞（`segment.model_segment` / `fly.fly_segment`）：每个词在它说出的那一步听到（`TimeClock`）、时限 = 观测从 `firstRow`
  起剩下的时间 × 超时倍数（`fly.model_time_limit_s`，`prior_free_generation.limits_s` 的镜像，测试钉住）、判决按模型指的跑道；
  答复只给从词那一步起的航迹与判定。执行器是确定的，所以这就是导出样本自己的飞行：逐点比过（两者都有点的时刻，水平与高度取大；
  比较用的 `autopilotSampleGap` 随结果卡在 2026-09-29 删掉，AV38），2026-09-26 KRDU / KMSY 两个模型各 4 架 × 2 个样本、104 段
  最大差 0.000 m；测试
  `FreeGenerationTest` 让 `speak_and_fly` 自己的循环（照稿说话的说话者代替先验）和后端的飞法在真实执行器上逐状态比。只飞自己机型
  动力学的航班；词说出时或之前航班已结束的按名字拒绝（400，与前端 `row·step < endS` 同一个条件），标注器的门把航迹截在词之前的
  也拒绝；说在句子最后一步的词飞到结局（模型的最后一步不是落地）；句子从 `N_LOOK` 开口，步数不超过时限下能说的
  （`model_steps_max` = `rows_for`）；判决按句子最后指的跑道（与导出样本的结局相同）。下降角词：判决读的句子在它那一步
  重说生效的高度词（`judged_reading`），管子从它那一步起判，与真值相同；第二次许可不判（判决读第一次的截获）。答复 `source`
  写明飞的哪一句，前端核对；`observedS` 为 null，`offsetFromObserved` 只有真值有；`limits` 是整段重飞的。
  模型许可之后又说的航向词照判决原样判到航迹末尾（执行器在飞航道），读作出界——模型句子的读法，判决不改。
- 一段 = 被选中的那个色块：从词说出的一步飞到它的包络结束的
  `stopRow`——同列下一个词说出的一步，航向词再加一个提前量（它的带判到下一个航向词说出后一个提前量，下一个航向词照句子说出）；
  到了句子末尾就飞到落地，句子最后一步说的词按名字拒绝。**航向词多飞的那一截画成尾巴**：从执行器听到同列下一个词的周期
  （答复的 `segment.nextWordHeardS`，按判决的 `words_said`；前端 `tailFrom` 是它在航迹上的下标，`autopilotRunAndTail` 切开）起，
  三维与四张读数图都画淡色虚线（`AUTOPILOT_TAIL_OPACITY` 0.45、`AUTOPILOT_TAIL_DASH`），图例写出它是什么——飞机已在飞下一个
  词，评判还算这个词（用户 2026-09-26 看成"多飞了一段"）。初态是观测飞机在那一步的状态（`flight_inputs(anchor=row)`），第 0 步是那一步
  六列生效的词，之后是段内的词，每条在执行器到了观测飞机听到它的位置时说。
- 规格：`outputs/POOLED/executor/*/spec.json` 里恰好一份由现在的执行器代码、为这个集合所属产物的词表写的
  （`replay.open_executor`）；否则拒绝并列出每一份的原因；那个目录里的规格一有增、删、移动或改写就重新找。集合必须是这个词表的
  样本格式与读法、从 val 抽的；产物与划分从样本的 `producedBy.artefact` / `cohort.split` 读。
- **只飞一个页面最新的一次**：请求带页面的 `clientId`（`TRAINING_AUTOPILOT_CLIENT_ID`，每次打开页面由 `getRandomValues` 生成
  128 位——不用 `randomUUID`：它只在 https / localhost 下存在，http 打开时应用会白屏）和按页面发出先后递增的 `seq`；后端一次飞一段，
  同一页面编号更大的请求一到，这个页面编号更小的请求——排队的不飞，正在飞的在下一个周期前停下（`fly_until` 每个周期先问
  `superseded()`），晚到的立即拒绝——以 409 结束；以页面的编号为准，不以到达后端的先后为准。连点几个色块只飞最后一个；别的页面不受影响。页面早已断开的请求，后端写回时只记一行
  `client gone`（`http_server._send_json`），不报错。
- 状态码：请求不对（缺字段、没有 `clientId`、列名、不是机场代码的机场、那一步没说这列的词）400（`RequestRefused`）；集合或航班没
  列出 404（`NotListed`）；被同一页面的新请求取代 409（`Superseded`）；机型没有动力学、按数据飞不了 422（`NotFlyable`）；其余列出
  了却飞不了 500，写出原因。
- 航向词的判定：它生效期间（下一个航向词被听到之前）执行器离开它自己去切入航道的，不管有没有可判的行都记为出界；动力学失败时
  航向带照样画（判决读的是失败状态之前的行，航迹保留了这些行）。选中的航向带若被段尾截短（段尾按句子步、带按飞过的步，执行器
  更早听到下一个航向词时前者可能先到），答复按名字拒绝（`payload.band_cut_by_stop`，500）；只查段尾结束的飞行（`ended_at_stop`：
  到了段尾且结局是时限——越过入口没截获后执行器还会接着飞）。段尾与听词都只在开始一步的周期上，所以两步的提前量下听到的
  下一个航向词总放得下；会截短的是没有上限的距离词钟一步越过下一个词、或更长的提前量——2026-09-25 全部 3,526 个航向词试飞，0 次。
- 前端把答复绑到屏幕上这一段：同一架航班、`endRow` 是色块的终点、词表规格相同、**告诉执行器的词就是句子条这一段显示的词**；
  航向带的行是执行器自己飞过的步，以判决读到的飞出航迹为界、不以句子段尾为界（执行器可能晚听到下一个航向词）；
  对不上整份拒读；答复只画在它飞的那一句上（`autopilotOnScreen` 比 `source`）。答复格式 `aeroviz-autopilot-segment-v7` 两边钉住
  （v7：模型的句子带 `augmentation`，增强起点的样本从挪过的起点飞，AV35）
  （v5：模型的句子带它说话时的程序屏蔽 `procedureMasks`——名字和数据摘要，后端重建后核对，不一致按名字拒绝；在程序高度下说的句子
  飞完按自由生成的规则 `fly.glidepath_stop` 截在下滑道下边界的那一步，结局 `below_glidepath`；`GlidepathStopTest` 逐架钉住它与
  `glidepath_stops` 相同）（`SCHEMA` / `TRAINING_AUTOPILOT_SCHEMA`，判定状态与结局
  名也是镜像）；它带 `timing`（后端墙钟：等待；加起来等于总计的各项——集合与规格、重建航班或沿用、准备这一段、执行器与算了的周期数、判定、
  写答复；`flyS` 只是执行器的周期，装配物理量算在"准备"里）。单步飞法由
  `test_autopilot_segment.StepperTest` 钉住：单条执行器在后端的飞法下，不设段尾时就是 torch 执行器的 `executor.fly`（周期、词钟时刻、
  模式与限制相同，状态只差舍入），设了段尾时等于它在词钟首次把一个开始一步的周期放到段尾处截断；装配由 `SetupTest` 钉住（与
  `replay.fly_sentences` 的输入、跑道、图、进近速度、时限、词钟相同）；前端的四个镜像名由 `MirrorTest` 钉住。
- 显示：句子条一行只写**在不在包络内**、"N s flown · computed M ms"（飞得不好时加一个结束方式的短标签），不写词（选中的色块就是它；选中已移到别的词时才写出飞的是哪个词），
  词与完整读法在它的提示里，这一行不换行——头部的按钮不再被它挤到第二行（2026-09-27）；没飞成时这一行红色 "not flown"，原因在
  提示里，按钮变 ↻ Fly again；三维飞机标签走模拟时钟"已飞 / 全段 s simulated"。面板里原来的结果卡 2026-09-29 删掉（AV38）。
- **颜色按判定**：在包络内蓝 `#2563eb`，飞出包络整条换成醒目的红 `#ff2d2d`（`autopilotColour`：三维航迹、地面投影、飞机与
  标签、读数图的线、句子条那一行的判定）。
- 画法：与执行器回放的青色分开；三维里飞机按加速的实际时间把这一段飞出来（至少 8 倍、不超过 20 s，
  CallbackProperty，不碰 `viewer.clock`；飞完换成静态属性，不再每帧重建，被地形挡住的部分也画成虚线），读数窗口里四张图
  各一条蓝线，从观测线上说词的那一点出发。只有一个状态的答复（第一个周期就动力学失败）没有线可画（`autopilotHasLine`）。
- 后端第一次收到这个请求时才载入 torch 与 ts_transformer（常驻内存约多 470 MB）；一次一段（锁）。**一个集合的航班在它第一次被请求
  时一起重建**（`open_flights`：一次 `rebuild_series`，划分的信号、程序文件和到达清单各读一次；约 3 s，只一次），之后留在进程里，
  集合里每架航班的请求都是毫秒级（原来每架新航班重建 1.5–2 s）。
  后端不热更新：改了这部分要重启后端。

### AV42 · 飞机用三维模型，姿态是导出器算好的（2026-09-30）

- 用户（2026-09-30）：飞机不用点表示，用飞机模型，绑定真实的坡度、航向和迎角，整个 Training 模块都改。设计与分步在
  `36-2026-09-20-training-module.zh.md` §4.12。**迎角选 b**：机头俯仰只取航迹角，迎角只写进标签——项目的升力线
  `CL = 0.2 + 5.7·α`（`simulation/aerodynamic_model/simulator.py`）没有襟翼，最后进近 70 m/s 时读出 α ≈ 15°，画上去机头会抬 12°。
- **姿态只在 Python 里算一次**（`learning/ts_transformer/experiments/training_attitude.py`），写进每条导出航迹的
  `attitude` 块（`headingDeg` 罗盘度、`pathAngleDeg`、`bankRightDeg` 右坡度为正、`attackDeg` 读数，与航迹逐点对齐）；
  前端只读和插值（`data/trainingAttitude.ts`：`readAttitude`、`poseAt` 航向走短的一边、`poseText`）。
  - 执行器飞出的航迹（回放、模型句子、增强起点、窗口里被指挥的飞机、实时 Fly）：执行器的状态行，坡度与载荷系数取从这一行
    开始的那个周期的指令；航迹最后一行取在它结束的那个周期（批里执行器会在一架飞完后继续推它，之后的周期不是它的）。
    气动参数是这架实际飞的机体（包括代用机型）。
  - 观测航迹（真实句子集合、窗口集合的记录与其他飞机）：`rebuild_series` 重建 → `states_from_channels` → 训练 teacher
    用的反解 `outputs/dynamics/inverse.actual_controls`（thrust-fraction 合同）。动力学查不到机体的航班（C31）只有航向与航迹角，
    坡度与迎角为 null：画成机翼水平，标签写 "bank — (no airframe)"。
  - 窗口导出从 `fly_windows` 返回的循环读每组执行器的 `flown()`，第 k 个记录对应执行器第 `min(k × 每步行数, 飞过的周期数)` 行，
    逐点核对与循环自己的位置相同；`traffic_window*.py`、`autopilot/`、`outputs/dynamics/` 一行没改，执行器、标注器、场景边的
    源码 sha256 不变。
- **格式换名**（两边一起，旧名按名字拒读）：集合 `aeroviz-training-sample-v8`、`aeroviz-training-traffic-v2`；叠加层
  `aeroviz-training-executor-v5`、`aeroviz-training-generation-v5`、`aeroviz-training-augmented-generation-v3`、
  `aeroviz-training-window-generation-v2`；实时 Fly `aeroviz-autopilot-segment-v8`（后端 `FlightContext.aero_params`）。
  **已发布的数据仍是旧名**：合并这些代码就必须同时重新导出并发布、重启 5173 与 8765（§4.12 第 e 步）。
- **画在哪**（`scene/trainingEntities.ts`：`aircraftModel`、`placeAircraft`、`poseOrientation`；模型 `/models/aircraft.glb`）：
  单机时光标处读的那条航迹上一架（`hooks/useTrainingAircraftLayer.ts`：真实句子在观测航迹上，模型句子从它第一个预测步起在
  样本航迹上，航迹结束后停在结束处；窗口时不画，由交通层画）；实时 Fly 那架（方向随回放时钟）；窗口里每架按 AV39 的角色
  （焦点白色加黄色轮廓、被指挥的按读法着色、回放与背景变淡）。
- **一个方向约定**（`utils/aircraftOrientation.ts`）：glTF 机头朝 +x，所以 Cesium 航向 = 罗盘航向 − 90°，俯仰抬头为正，右坡度
  为正；Fly、起始位置预览、Optimize 的回放都改用它（`compassFromPsiDeg` 把模拟器的数学航向换成罗盘），方向与原来逐位相同
  （审查核对过）；`aircraftOrientation.test.ts` 钉住机头、俯仰与右坡度的符号。
- 试导出（2026-09-30，KRDU，只用 CPU，写在临时目录，不碰 `public/data`）：真实句子集合与执行器回放除 `attitude` 外与已发布的
  逐字节相同；观测坡度中位 0.4°、p95 19.8°、最大 35.9°，40 架里 4 架没有机体；`check-publication` 0 错误。

### AV41 · a prediction that passed on another runway has its own status and colour (2026-09-30)

(Numbered AV40 when written by the generation-grading session the same day, beside the failure-red AV40; renumbered
2026-09-30 so each ID names one entry.)

The two-tier generation records (ts runner R35) are graded against the OBSERVED flight's runway; the grading (R38) grades
every sentence that crossed another runway again on that runway. The publisher hands that grading's evaluation report to
`build_scenario_comparison_czml.py --landed-runway-report`: such a flight takes the landed-runway verdict and its
deviations; passing there is **status `otherRunway`**, failing there `offTarget`; its index record names `landedRunway` and
`observedRunwayVerdict`. The frontend paints `otherRunway` in `PREDICTION_OTHER_RUNWAY_COLOR` (light sky blue
`rgb(110, 200, 235)`) — never the same-runway pass green, on the user's word — for both prediction halves (the lookback
faded, as AV16), names it in the legend ("Pass on another runway" since 2026-11-15, AV67) and in the flight list
(`flight-table-otherrunway`, its title naming the landed runway). `isComparisonGroup` accepts the status; an index with an
unknown status is still refused whole (and `otherRunway` without a `landedRunway`), so **the frontend must know a
status before any index carries it**. The category's evaluation report, its `evaluation` block and the Details window
stay graded on the OBSERVED flight's runway; the summary's terminal-compliance section counts the `otherRunway` flights
apart ("not counted as a pass below"), and the builder refuses a landed verdict that is not a solved pass / fail /
indeterminate on another runway.


### AV43 · 四个任务：Evaluation、Training、Fly、Optimize；Compare 并进 Fly（2026-10-01）

- 用户（2026-10-01）：Observe 这个名字不对，改叫 **Evaluation**；它里面的 Baseline 改叫 **Ground Truth**；Compare 并进 Fly，
  要系统地改。顶栏的任务从五个变成四个：`WorkbenchMode` = `evaluation | training | fly | optimize`。
- **Ground Truth** 就是观测到的 ADS-B 航迹本身。结果来源下拉框里它的值是 `groundTruth`（`TrajectoryResultSource`），筛选框叫
  "Ground Truth verdict"，评估块的标题是 "Ground Truth Evaluation"（详情窗口 "Ground Truth Evaluation Report"）。
  已发布数据里的字段名不改：比较索引 `rawKinematics.observedBaseline` 是 Python 构建器写的契约，改名要重新发布。
- 同日用户又把 Training 这个模块改名 **Learning**——只改模块的名字（顶栏标签、左栏标题），里面讲的仍是模型的训练（集合、轮次、
  "Training details"），所以模式名 `training`、代码和数据格式里的 training 都不改。随后 Evaluation 的标签也只改名为 **Evaluate**
  （模式名 `evaluation`、"Ground Truth Evaluation" 等摘要不变）。同日用户定了顶栏顺序：**Fly ‖ Optimize · Learning · Evaluate
  ‖ Procedures**——任务分组（`TASK_GROUPS`），每组（第一组除外）和 Procedures 开关前面空一格，同一条
  `.workbench-task-group-start` 规则。
- Fly / Optimize 面板的文字颜色定在 `.pilot-panel` 根上（`#e0e6f0`，同 `.training-panel`），三种行（设置、步进、选项）的字段名
  一条规则 `#cbd5e1`：原来 Controls 的标签没有自己的颜色，继承了页面默认的深色，压在深色左栏上看不见。
- **`PilotPanel` 直接拿工作台的任务当模式**（`mode: "fly" | "optimize"`，必填）；面板自己的标签行、`onRequestMode` 和左栏的
  两张映射表都删了。
- **Fly 是一架飞机、一套操纵量、两种飞法**：同一个起点（Edit 设定，或 RNAV 跑道的公布 RNAV 点）和同一套操纵量（2026-11-04
  起是三条指令：推力百分比、坡度、载荷因数，见 AV59；下面写到的迎角和 Simulation 选择随 AV59 删除），
  1. **Live flight**：Start / Pause / Reset / End，键盘实时改操纵量（原来的 Fly）；
  2. **Compare dynamics**：把这套操纵量**固定住**飞一段时长，四种动力学写法各飞一遍比漂移（原来的 Compare）。四种写法共用
     载荷因数参数化，所以 Simulation 选 Alpha 时 Compute 不可用，面板写明原因。Compare 原来自己的推力/坡度/载荷因数输入框删了；
     坡度范围统一为 ±45°（原 Compare 是 ±60°）。
- **两种飞法轮流占屏幕**：Compute 结束实时飞行（`stopPilot`）；Start / Reset 清掉比较结果。改任何操纵量或 Simulation 都会清掉
  已算好的比较（`changeControls` 是用户改操纵量的唯一入口）——那次比较飞的是改之前的操纵量；被清掉的只是这次的结果和它的图，
  历史平均图不受影响。后端请求进行中（Compute、Start、Reset，`isBusy`）操纵量和 Simulation 都锁住，回来的结果一定对应屏幕上的
  操纵量。
- **两份状态，不混用**：`useLiveFlight` 的 `snapshot` 是后端实时模拟的状态，`playbackSnapshot` 是 Fly 的比较 CZML 回放按时钟采样的状态；屏幕上
  读数用的 `snapshot` = 没有载入比较时取前者，否则取后者。所以去别的任务再回来，暂停着的实时飞行仍是"Resume / Paused"、飞机还在；
  Start 只在实时会话还在时（`isLive`）才接着飞。
- **回放卸载时停掉它驱动的时钟**（`useDynamicsComparisonPlayback` 的清理里 `shouldAnimate = false`）：否则正在播的比较被 Start、
  改操纵量或换任务卸掉后，时钟还在空转（浏览器核对时发现）。
- **RNAV 跑道只用来选起点**：Fly 用它列出可选的起点 RNAV 点（`startRunwayId`），并引导地图上的放置。RNAV 点按跑道读取
  （`rnavFixes`），换任务不重读。（单机 Optimize 的目标跑道 2026-11-04 随它删除，AV58。）
- **底栏**：实时飞行在屏幕上时，`PilotPanel` 发布 `pilotTransport`，底栏驱动模拟循环；比较已载入时撤回（`null`），底栏驱动
  Cesium 时钟（比较是时钟回放）。后端的比较 worker 由第一次比较启动，闲置 600 s 后回收（AV58，没有页面会话）。
- 底栏的实时传输在 `useLayoutEffect` 里发布：进入 Fly 的第一帧就是模拟按钮，不会先闪一帧时钟按钮。
- 测试：`PilotPanel.test.tsx` 新增六条（比较飞的是面板自己的操纵量、Alpha 下不可用、改操纵量清掉结果；两种飞法的交接与底栏；
  暂停的实时飞行跨 Optimize 保持；Optimize 回放后 Start 重新开始；Fly 选的 RNAV 点切到 Optimize 仍在；Compute 期间锁住操纵量、
  改 Simulation 清掉比较），`WorkbenchBottomBar.test.tsx` 的 Fly 无传输用例改成"驱动时钟"。

### AV44 · 相机面板是一个拖动圆盘：绕屏幕中心点转，航向/俯仰在拖动里累加、不回读（2026-10-03）

`HUD.tsx` 的 Camera 面板用一个"从相机看地面"的小圆盘取代了按钮行：左右拖是航向（圆盘跟手转，向右拖航向减小），上下拖是俯仰（向下拖更接近俯视，
圆盘更圆），旁边的竖条拖动缩放（上拖拉近，松手弹回），滚轮在两者上都缩放，双击圆盘回到正北。纯数学在 `utils/cameraDial.ts`（有测试）。

- **绕屏幕中心的地面点转，不是原地转头**：按下时取一次焦点（`globe.pick`，约 1 ms）和距离，整个拖动用同一个点
  `camera.lookAt(focus, HeadingPitchRange)` + `lookAtTransform(IDENTITY)`；中心是天空时退回原地 `setView`。俯仰限在 −89°…−1°
  （相机在焦点之下看到的是地面背面）；起始俯仰在按下时夹进这个范围。
- **航向/俯仰在拖动里自己累加，不从相机回读**：`camera.heading` 在相机位置量，轨道在焦点处量，长距离下两者不同——回读会让圆盘来回跳。
  拖动期间 10 Hz 的读数也不覆盖圆盘的航向/俯仰；松手后才回到相机的读数（可能有一次小跳）。
- **读数按显示精度取整再比较**（航向/俯仰 0.1°、高度 1 m、经纬度 1e−4°，航向 359.95 记作 0，不是 360）：相机不动时面板不重渲染。
  量过的代价：按下约 1 ms、每步拖动处理 + React 刷新 2–4 ms，场景每帧约 12–17 ms，所以圆盘不比三维画面慢。
- 拖动只认主键、主指针，失去指针捕获就结束；按下时 `cancelFlight()`（Side / north-up / Reset 的飞行会和拖动抢相机）。
- 已知：Follow camera（`trackedEntity`）时相机归 Cesium 的跟踪管，拖动无效——旧按钮也一样。

**Layers 在相机面板下方（2026-10-03）**：图层开关不再是顶栏按钮打开的抽屉，而是 `HudLayers`（`HUD` 的 children，`App.tsx` 传入；本地地形演示页的 HUD
不带它，那里的图层是页面自己的状态）：默认折叠，标题显示"开着的数/9"；展开后一图层一个胶囊（真 checkbox，键盘可达），范围环开着时多一行半径（滑块 +
数字框，1–50 km），本地地形开着时多一行来源摘要；Labels 是 Obstacles 的子开关，只在 Obstacles 开着时出现（排在它后面、缩进），关掉 Obstacles 就收起它（它自己的开关状态保留），标题的计数只数看得见的（完整坐标系名在 tooltip）。已删除：顶栏 Layers 按钮、`LayersDrawer`、`layersDrawerOpen` 状态，以及
"Legacy FAF OCS Debug"图层（`ocsSurfaces` 键和只服务于它的 `useOcsLayer`；`ocsGeometry.ts` 和它的测试随后也删了，2026-10-03）。

### AV45 · 阶段 A 的 Training 视图：五列、闭环句子、飞出来的路径、DA 点（2026-10-04）

两阶段模型阶段 A（词表设计 §12.1 A23）把已有的 Training 视图改到新词表上，没有另建一个视图。读的文件只有 `training/index_v4.json`
（`aeroviz-training-index-v2`）和它列的 `aeroviz-training-sample-v9`；旧视图的 `training/index.json` 不读，别的 schema 名按名字拒绝，
说出读到的和要的（`check-publication` 同）。

- **五列**：runway（含 go-around）、heading（相对跑道航向）、altitude（机场标高 E 之上的高度，或 "no level-off"）、angle、speed；
  没有 approach 列。每个词自带 `says`（Python 的 `Words` 解好的），前端不解码。
- **两种句子**（句子条的标签页）：`Labelled`——标注器对观测航迹的开环读法，2 s 行；`Δ 2/4/8 s`——闭环读法对执行器说的词，从第一个预测步起
  每 Δ 一行，闭环读法**加的词**（`correction`）画成橙色虚线带、左边一个橙色小三角。`trainingIntervalS` 是选中的 Δ（null = 标注句）。
- **一条时钟**：航班时间，从观测航迹第 0 行起。闭环 `states` 的第 k 行是观测第 `firstRow + k` 行，第一个预测步在 `flownFromRow`；
  词的行、法官的包络行和实时答案的周期都从那里数（`trainingReadingOf`）。词与包络的对应：闭环里包络行 = 词的 Δ 行 × Δ/2。
- **飞出来的路径**：闭环 `states` 从 `flownFromRow` 起，和观测航迹一起画在三维、平面图和三张时间图里；包络判的是飞出来的路径。
- **结果与 DA 点**：`replay.outcome`、`replay.crossing`（可为 null）、`crossing.decision`（可为 null）——句子条的两个小块、左栏的"Flown flight"几行、
  读回窗口底下一句、三维里的 DA 点（过了绿、没过红）；详情页"Flown flights"列出每个航班每个 Δ。
- **点一个词**：`POST /autopilot/segment`（`aeroviz-autopilot-segment-v9`），请求里的 `row` 是该词在 `closedLoop[Δ].words` 里的 Δ 行；答案的周期（1 s）
  从第一个预测步数起，读入时加上 `startS`；答案必须是句子条上那个词的一段，否则按名字拒绝。标注句不飞。
- 删掉的：叠加层（执行器回放、先验预测）、模型自己的句子、多机窗口、增强起点、程序掩码、approach 列的捕获转弯和走廊。
- 测试：Vitest 用 Python 写出的夹具（`src/data/__tests__/fixtures/stage_a/`，经 `stageA.ts` 读），不手写、不手改。

### AV46 · a traffic window's `traffic` field: the recorded aircraft around the commanded one, on its clock (2026-10-05)

**Retired 2026-11-20** (architecture review §5, the user): the builder no longer publishes M1/M2 runs; every `traffic:`
mode is refused by name, so nothing writes `traffic` or `scene` any more (the frontend's readers of them are left, a
frontend change the user has not ordered). The text below is the record.

`build_scenario_comparison_czml.py` publishes the windows of `optimization/traffic_optimization.py m1` with no
extra argument: **a `--summary` whose `mode` is `traffic:m1`** (a MIRROR of what `traffic_optimization.py` stamps) requires
every SOLVED group's `<flight_key>_traffic.json` (the path is the group's states file name without `_states.json` plus
`_traffic.json`, as `scenario_batch.sidecar_filename` builds it; schema exactly `optimization-traffic-v3`, a MIRROR of
`traffic/loop.py` `TRAFFIC_RECORD_SCHEMA`) and reads the arrivals roster the summary names
(`optimization_config.traffic.selection.manifest`). Refused by name: a missing sidecar, another schema, another flight's
sidecar, a roster whose `schema_version` is not the current `harvest-arrivals-v7-measured-crossing-in-slice` (a MIRROR of
`data_pipe/trajectory_data_process/harvest/arrivals.py` `SCHEMA_VERSION`), a recorded `flight_key` the roster lacks, a roster whose
entry time for the commanded flight differs from the record's `source.entry_time_utc` (not the harvest the run flew). An
UNSOLVED row (its baseline failed: a failed record, no sidecar) gets no `traffic` field and is not refused. A summary of any
other mode is published as before — except that any other `traffic:` mode (an M2 block summary, `traffic:m2`) is refused by
name, not published as a plain category. The group's index entry gains `traffic: {outcome, recorded, startOffsetsS}`:

- `recorded[i]` is `ref-<flight_key>` of a recorded aircraft, the logical reference id the group's own reference carries,
  resolved by the frontend in the ARRIVAL window of the canonical observed datasource (AV12), not in the full-track
  `trajectories.czml` (the real KRDU file also holds all 507 distinct keys of the 50-window sample).
- `startOffsetsS[i]` is the seconds that aircraft's `entry_time_utc` comes after the commanded aircraft's (negative: already in
  the scene), to the millisecond, from the roster. **Why it exists:** no CZML holds an absolute time — every flight of
  `trajectories.czml` and of the arrival window starts at the same fixed epoch at its own `t = 0` (its own terminal-ring
  entry in the arrival window). The group's own reference needs no shift (the commanded record is on the same kind of
  origin), but a recorded neighbour drawn unshifted would start at the commanded entry.

The `categories.json` entry carries only the fields every entry carries (key, label, dir, groups, constrained): a field the
picker's guard did not list would empty the airport's picker for everyone (AV6). The index's extra field is ignored by guards
that do not know it (dev-two-tier's `isComparisonIndex` accepts the built index); this frontend's `isComparisonGroup`
shape-checks it (`outcome` a string, `recorded` all `ref-` ids, `startOffsetsS` finite numbers of the same length) and
refuses the index otherwise.

Frontend (`utils/comparisonTraffic.ts`, `useComparisonTrajectoryLayer`, 2026-10-06 "one window at a time"): **an index of
windows is drawn ONE window at a time** (`isWindowIndex`: a `traffic` group, no `scene`) — the selected flight's group
(`selectedFlightId`: a Flights table row, a result row), **the first shown group by default** (the layer selects it after the
load, so the table row is lit); **only a selected GROUP KEY changes the window** (`requestedWindow`) — a cleared selection
(Reset view) or a flight of no group leaves the window drawn, and a swap starts by clearing the layer's last error. Every window has its own clock (`t = 0` at its own entry): drawn together
(as before 2026-10-06), one window's neighbours flew beside another window's controlled aircraft, which read as a separation
the optimizer never faced. The other windows stay in the Flights table (the references of all shown groups are still
loaded for the list), but their reference, their result paths and their neighbours are hidden: reference and result
entities carry `show` for the shown window only, and the neighbours of a window are **fetched when that window is first
shown** (a cache by flight key; a window swapped back to is not fetched again), the previous window's neighbour data source
removed before the next one's fetch. The viewer clock is the shown window's own span (its reference and result paths,
`windowSpan`), reset on every swap. **"Scene time (UTC)"** (`components/SceneTimeReadout.tsx`, above the transport bar; the clock
reading stays in this leaf, the layer publishes only `AppContext.sceneTime = {startUtc, epoch}`): the real time at the clock's
position is `startUtc + (clock − epoch)` — the display epoch is synthetic (`index.epoch`), a window's `t = 0` is its commanded
flight's roster **entry** (asked of the backend's roster of the day the flight lands on, `GET /traffic/arrivals`, cached by
flight key: a published M1 index holds no real time; a lookup that fails is a WARNING of the layer ("Scene time unavailable: …",
not the red error banner — the window is drawn all the same; it goes with the window), an M2 scene's is `scene.startUtc`. Shown only while the scene is (a published category: with the Trajectories
layer on); redrawn at most 4 times a second. The recorded keys of the window are requested from the backend with `window=arrival`
(the same `fetchArrivalWindow` as the references), **split into requests of at most `MAX_FLIGHT_KEYS_PER_REQUEST` = 1000
keys** (`data/observedTracks.ts`, a MIRROR of the backend's `MAX_TRAJECTORIES_PER_RESPONSE`, pinned by a builder test). Each
neighbour is the window's own copy, id `traffic-<group>/<flight_key>`, with `position.epoch` (and the orientation's) moved by
`startOffsetsS[i]`, **pink `COMPARISON_TRAFFIC_COLOR` `rgb(255, 110, 199)`** on track and aircraft model (no other comparison
colour). Only `DEFAULT_MODEL_BUDGET` (20) neighbours carry an aircraft model (`planTrajectoryModels`, as the references;
`model.show`), the rest stay tracks; the budget is planned over the neighbours that are drawn (see the clip below), not over
those cut away. Each neighbour has an availability interval (until 2026-11-04 it vanished when its track ended; since then, on
a window's own clock, it is drawn as the window's other tracks and parks at its last point: AV57). **The neighbours never move
the viewer clock — its bounds are the window's own span — and each neighbour's availability is clipped to that clock on
purpose** (`clipAvailabilityToClock`): a neighbour airborne at the clock start shows from there, mid-flight; one that enters
after the clock stop is not shown — it is not even loaded (its copy is dropped before the data source is built); a window
with neighbours but no span to cut them to (the backend served no track for the window's own flight) is an error, not an
uncut draw (offsets of the 50-window sample run from -914 s to +1997 s against windows of about 445 s, so some neighbours of
every window are cut). A group not in the sample (the runway selector, the sample count) is not loaded; tearing the layer
down — or a reload — removes everything with the other sources, a teardown during a neighbours' fetch loads nothing. The
neighbours follow the Reference switch and show their callsign on hover. The outcome is in the flight list row's tooltip
(`<flight_key> — <label> — traffic: <plain name> (<raw outcome>)`, `utils/trafficOutcome.ts`, AV48), only while the
comparison is active.

**The legend of a traffic category** (`buildComparisonLegend` → `traffic: "windows" | "scene" | null`, rendered by
`ComparisonLegendList`, shared by the Evaluate options and the Optimize panel): the reference switch reads **"Controlled
aircraft — its record"** (white), the result switch **"Controlled aircraft — optimized path"** (the existing simulator
blue), and a pink row **"Recorded traffic — not controlled"** (`COMPARISON_TRAFFIC_COLOR`; in a scene
**"…, outside the scheduled set"**, AV47). Any other category keeps "Reference" and "Optimize results".

### AV47 · an M2 run as one scene: every group on one clock, the background once (2026-10-06)

**Retired 2026-11-20** with AV46 (see there). The text below is the record.

Contract: `docs/optimization/multi_aircraft_optimization/design.md` §9 "Viewer, M2: one scene". An M1 run is a set of
independent windows (AV46); an M2 run (`traffic_optimization.py m2`: the scheduled blocks of one directory, one
`summary.json` of mode `traffic:m2`) is ONE scene, because its aircraft are scheduled against each other.

Builder (`build_scenario_comparison_czml.py`; no flags, everything from the summary). `traffic:m1` and `traffic:m2` are the
only `traffic:` modes it publishes (MIRRORS of `traffic/__init__.py` `M1_MODE`, `M2_MODE`; any other is refused by name). The
roster is `optimization_config.traffic.selection.manifest` (current arrivals schema only, as AV46). The scene clock starts at
`S` = the **earliest `entry_time_utc` of all groups, solved and unsolved**; every group's entry is read from the roster and
cross-checked against its record (a solved group's states file, an unsolved group's eval file; a different entry means the
roster is not the one the run flew; a group the roster lacks is refused by name). Each group (solved or not) gets
`scene: {startOffsetS, outcome, delayS}`: `startOffsetS` its entry minus `S` (to the millisecond); a **solved** group takes the
`outcome` and `slot.delay_s` of its block sidecar (schema exactly `optimization-traffic-block-v3`, a MIRROR of `traffic/block.py`
`BLOCK_RECORD_SCHEMA`; a missing or other-schema sidecar is refused by name); an **unsolved** group takes the row's `reason`
as its outcome (a row without one is refused) and its delay from `summary.blocks[].slots` by `flight_key` (`null`: it has no
slot). **Its optimizer and simulator paths are written on the scene clock** (their times plus `startOffsetS`; the record's own
`finalTimeS` is still its flight time). The index gets `scene: {startUtc, background: {recorded, startOffsetsS}}`: the
background is the union of the solved sidecars' `recorded` minus every group (a group is never background), sorted, each once,
as `ref-<flight_key>` ids with roster entry minus `S` (negative: already there before the scene starts); a key the roster
lacks is refused by name. The `categories.json` entry carries the base fields only (key, label, dir, groups, constrained). A
group of a scene index carries `scene` and never `traffic`.

Frontend (`isComparisonIndex`: an index with `scene` has it on every group, an index without has it on none; a group with
both `scene` and `traffic` is refused). `selectComparisonGroups` shows **every group of a scene — no sample, and the runway
selector cuts nothing** (a group left out would leave the others' separation unexplained). The backend serves each reference on
its own entry clock; `sceneReferencePackets` moves each scene group's reference by its `startOffsetS` (ids stay the flight
keys), and a reference is **available only while it flies** (on a shared clock one that has landed must not hold at its
runway for the rest of the scene). The viewer clock is the groups' spans on the scene clock: the result files' clocks (written
on it) and the shifted references' spans, **not** the backend's document clock (it is the unshifted references'). The background
is requested once for the whole scene (in requests of at most `MAX_FLIGHT_KEYS_PER_REQUEST`), drawn once per aircraft (entity
`traffic-scene/<flight_key>`) in the neighbours' pink under the same rules as AV46: `DEFAULT_MODEL_BUDGET` aircraft models,
the Reference switch, availability clipped to the clock (a background aircraft that enters after the clock stop is not even
loaded; no clock is an error). The group references are one backend request, so a scene of more than 1000 groups is refused by
the backend's key limit (the M1 sample path is cut to the sample count). The flight list tooltip of a scene group:
`<flight_key> — <label, if any> — traffic: <plain name> (<raw outcome>) — delay <delayS rounded> s` (no delay part when
`delayS` is null; names: `utils/trafficOutcome.ts`, AV48). A scene's legend is the traffic legend of AV46, its pink row
"Recorded traffic — not controlled, outside the scheduled set" (the background); a scene is drawn whole whatever the runway
selector says, and so is its legend.

Measured on the 12-group KRDU example (one 30-minute block): 12 groups (1 unsolved), 23 background aircraft, scene start
`2026-05-21T17:47:18.959Z`, group entries 0 .. 2076 s after it, groups' spans 0 .. 2501 s (the last result path ends at
2368 s); `check-publication` reports 0 errors.

### AV48 · the Optimize task's multi-aircraft mode: a backend job, its files fed to the comparison layer (2026-10-06; the scenario list instead of a date, T12)

**Retired**: the job panel 2026-11-03; what was left of it (the outcome names `utils/trafficOutcome.ts`, the scene clock
labels, `GET /traffic/arrivals`) 2026-11-20 with AV46/AV47. The text below is the record.

Contract: `docs/optimization/multi_aircraft_optimization/design.md` §10 (step T11). Backend: `apps/aeroviz_backend/CLAUDE.md`
("Traffic jobs"). **Optimize has a mode selector** (`OptimizeKindSelect`, in `WorkbenchLeftDock`): *Single aircraft* (the
default; `PilotPanel`, unchanged), *Multi-aircraft: one controlled* (M1) and *Multi-aircraft: all controlled* (M2)
(`TrafficJobPanel`, keyed by mode and airport). **The PilotPanel stays mounted — `hidden`, its scene off — while a multi-aircraft
mode is shown** (no playback on the clock, no target gate, no forced procedure display and so no touch on the top bar's runway
selector, no live-state readout, **no start placement or preview — an active placement is cancelled, its backup restored — and
no optimizer worker session, closed on hiding and opened again on showing Optimize (single)**; showing it again is a task
switch like Fly ↔ Optimize), so Fly ↔ Optimize and single ↔ multi never
lose what was set up in it.

- **Panel** (`components/TrafficJobPanel.tsx`; the list is `components/TrafficScenarioList.tsx`, the card `components/TrafficCard.tsx`,
  the pure parts `utils/trafficScenarios.ts`): **no date.** The scenario is chosen from the airport's catalog, computed in advance
  by `optimization/traffic_scenarios.py` and served by `GET /traffic/scenarios?airport=` (design §10.6; the user,
  2026-10-06: a date gave no hint which days hold data and which flights meet traffic). The panel fetches it when it mounts
  (once per mode and airport; a running job's polls do not refetch, re-sort or re-render it — the list is a `memo`; **starting a job
  leaves the list as the user set it — sort, runway, light switch, page, pick — pinned through the real `AppProvider`, dock and panel
  by `TrafficJobPanel.startKeepsList.test.tsx`**). **Header, by mode** (where **"loss of separation" is spelled out — once per panel, every
  later place says "loss"**): M1 "<withLoss> of <judged> arrivals have a loss of separation they answer for in their record (the
  records were checked every <stepS> s, <writtenUtc>)"; M2 "<N> blocks of <L> min with an arrival; sorted by the seconds their
  arrivals spend in loss of separation (the records were checked every <stepS> s)"; **"seconds in loss" is the plain word for the loss
  instants** (`lossSecondsTitle`, the title of every place it is said: check instants, <s> s apart, at which the aircraft is closer
  than its separation minimum and answers for it; the number is the instants × the census step); the light switch's title says
  "CWT category I"; both then the one line of what a loss means — a loss between recorded aircraft as flown, a mark of dense
  traffic, not a promise that the optimized flight has one (§10.6 "Interpretation"); a catalog whose `config.limit` is set (a
  timing smoke) says "Partial census: only the first N arrivals by landing time were judged". **The dock is 242 px wide: a row is a
  two-line CARD, not a table row** (`role=option` of a `listbox`; the text wraps at spaces, never mid-word, nothing is clipped;
  Enter and Space pick like a click; the card's title and, once it is picked, the "Selected: …" line hold the rest). **M1 card**
  (catalog schema v2 has `category`, the CWT wake category): `AAL1286 · B738 · 23L` over `2026-09-21 03:32 UTC · 124 seconds in loss`
  (callsign — the flight key's first field when null —, type, runway; landing, seconds in loss); a checkbox **"Hide light aircraft"
  (title: CWT category I), on by default** (C172/SR22 practice traffic tops the ranking otherwise; the count line says how many light aircraft it hides
  **from the list as filtered by the runway**; hiding one that is picked clears the pick). **M2 card**: `2026-05-15 17:30–17:45 UTC`
  over `6 arrivals · 5 controllable · 198 seconds in loss · 23L, 23R, 32` (the arrivals that land in the block, those that are
  CONTROLLABLE — have an aircraft dynamics model, so a job can fly them —, seconds in loss, runways joined with commas and kept on
  one line: `traffic-job-keep`, `white-space: nowrap`); the block length select (15, 30 (default), 60 min;
  `TRAFFIC_BLOCK_LENGTHS_S`, a MIRROR of `traffic_job_files.BLOCK_LENGTHS_S`). **Start is disabled for a block with no commandable
  arrival and the panel says why** ("no arrival in this block is controllable (has an aircraft dynamics model)"); **"controllable" is
  the one word**, on the card and in the Selected line, its definition in a title (`CONTROLLABLE_TITLE`). A **"Sort by" select** above the list
  ("Most losses" — the default, the catalog's own order, ties keep it —, "Fewest losses", "Earliest", "Latest") and the **runway**
  select, **labelled "Show runway"** (the top bar's runway control is another thing; M2: a block that holds it); **the selects sit two to a row at full width and their labels are at most 13 characters, so a
  select never clips its text** (half a 242 px dock); **100 cards at a time** ("Showing 1–100 of N · Show 100 more" under the list: no row is dropped;
  any change of view — length, filter, sort, the light switch — starts at one page again, so a change of block length draws one
  page, never 6,448 cards); the line above says "N of M arrivals with a loss" / "N of M blocks"; the list scrolls in ONE fixed-height
  area (34vh, vertical only). **What clears a pick and what does not**: a FILTER that hides the picked row (the runway, the light
  switch) clears it — Start waits for a visible row; a change of block length clears it (a 15-minute block is not a 60-minute one); a
  pick the view merely no longer SHOWS (a sort moved it, it is on a page not drawn) stays picked and named in the "Selected" line.
  Start runs the M1 job for its `flightKey` or the M2 job for `blockStartUtc` = its start and `blockS` = the length. **A missing
  catalog** is the backend's message shown as it is (a 404 naming `python optimization/traffic_scenarios.py --airport
  <ICAO>`; a catalog of another schema a 500 naming the schema found), `fetchTrafficScenarios` rejects with it, and nothing can
  start. **Loss kinds** by plain name (`TRAFFIC_LOSS_KINDS`, a MIRROR of `separation.py` `IN_TRAIL … AT_THRESHOLD`; an unknown kind
  is shown raw): `in_trail` "too close in trail on one final", `diagonal` "too close between dependent parallel finals",
  `radar_or_vertical` "under the radar minimum and not vertically separated", `at_threshold` "wake gap behind the aircraft over the
  threshold". **The catalog fields the viewer reads** (`isTrafficScenarioCatalog`; `TRAFFIC_CATALOG_SCHEMA` a MIRROR of
  `CATALOG_SCHEMA`, now `traffic-scenario-catalog-v2`; `LIGHT_AIRCRAFT_CATEGORY` a MIRROR of the last of `CWT_CATEGORIES`) are pinned
  by `data/__tests__/fixtures/trafficScenarioCatalog.json` (a MIRROR of the census writer's output, named so) — in Vitest the guard
  refuses the catalog lacking any one field, in `traffic/tests/test_scenario_catalog_mirror.py` the fixture's fields AND JSON types
  equal what `main` writes (null only for `callsign`, `type`, `category`, `limit`). The UTC day field, the block-start hour and
  minute selects, the day's arrivals list, the columns and their sortable headers are gone (GET `/traffic/arrivals` stays: the Scene
  time readout asks it for a flight's entry). **The solver settings are ONE plain sentence** ("Same settings as the batch
  experiments", `SOLVER_SENTENCE`) with the whole list in its title (`solverTitle`; `TRAFFIC_JOB_SETTINGS`, a MIRROR of the
  batch defaults — IM2). **An ICAO type code carries the plain name of the type as its title where the app has one** — the backend's
  aircraft catalog (`GET /simulation/aircraft`, read once by `useAircraftTypeNames`: today A320, B77W, C172) — on the M1 cards, in the
  Selected line ("type A320 (Airbus A320-200)"), on the result cards and on the stayed-record lines; a type the catalog does not
  list keeps its code and no title, and a catalog that cannot be read is a console warning, never an error (`TypeCode`,
  `utils/aircraftTypeNames.ts`). **Progress**: the job writes a `phase` in `progress.json` (`traffic_job_files.PHASE_*`, plain words:
  "reading traffic", "earliest arrival of each aircraft", "schedule", "optimizing k of n", "evaluation", "building the scene"; before its
  first write the backend says "starting", `TRAFFIC_PHASE_STARTING`, a MIRROR); **the panel shows it right under the header, above the
  list — in view however long the list is, the same for M1 and M2** — as it is, with the job's wall time as
  mm:ss ("optimizing 2 of 5 · 01:05", the clock restarts with each job) and, once the job knows its total, "N of M aircraft done · last:
  callsign"; `current` is the aircraft LAST FINISHED, not the one in work (`fly_block` reports after each aircraft; an M2 job is
  silent during its earliest-arrival solves, which come first — the phase says so).
- **Start is DISABLED while a job starts, runs or is being cancelled** — there is no Restart; the user cancels first, so a start
  never waits for a cancel.
- **Result**: when the job is done the panel reads its `comparison_index.json` and the status' `perAircraft` and `timing` (a done
  status always has them — `isTrafficJobStatus` refuses one without, the backend refuses a done `state.json` without them by name;
  **an index that lists an aircraft `perAircraft` says nothing of fails the job's view by name**), and — when the index draws an
  aircraft **off the landing gates** (`offTarget`: a yellow path) — **the evaluation report the index names**, from the job's files
  (`offTargetRows`: that aircraft's report row; a report the viewer cannot read, or without the row, fails the view by name; a job
  with no yellow path never reads it). **One two-line card per controlled aircraft** (the results list takes the panel's own
  height: no nested scroll box): line 1 `N850DP · H25B · 05R — <plain outcome>`; **line 2, M1**: `losses: record 143 → first solve 9 →
  final 0 · lands 6 min 40 s earlier than it really did (shortest published route at minimum time; the real flight was vectored) ·
  optimized in 12.3 s, CPU 11.8 s (3 solves, 1 failed)`; **line 2, M2, two labelled stages and two labelled times, so no number
  contradicts another**: `when flown: record 143 → first solve 9 → final 0 · after the whole block: 3 (from aircraft flown after
  it) · lands 4 s earlier than it really did · slot delay 80 s (after its earliest arrival) · optimized in 12.3 s, CPU 11.8 s (3
  solves, 1 failed, the earliest-arrival solves included)`. The record's loss instants come from the catalog row the job was started
  from (none there means 0, unless the census judged only part of the roster: "record ?"; **"record N at <s> s steps" when the
  catalog's check step is not the job's**: the two are counts of different instants); **first solve and final are the SAME kind of
  count as the record's — the instants the aircraft answers for, MD10 not applied (`answered_loss_instants` of `rounds[0]` and of
  `rounds[kept_round]`) —, and final is the solve the loop KEPT (MD14: the fewest counted loss instants, the earliest on a tie), not
  the last**; `after the whole block` is the aircraft's conflicts in the block's final check (a count of conflicts, "(from aircraft
  flown after it)" only when it is not 0). **"lands … than it really did"** is the record's flight time against the recorded
  flight's, ONE rounding for every sentence about it (`landingShiftS`, halves away from zero); **the note "(shortest published route
  at minimum time; the real flight was vectored)" is on the line of an aircraft that lands MORE THAN 60 s earlier, and "(its slot)"
  on an M2 line that lands later — there is no footnote**. **An aircraft off the landing gates adds `· missed the landing gates
  (yellow): lateral 41 m too far (341 m, limit 300 m); speed 3.2 m/s too fast (63.4 m/s, window 55.2–60.2 m/s)`** — the gates it
  failed and by how much, from its report row (`gateMisses`: `violations` `lateral`, `vertical`, `speed` with the row's `lateral_m` /
  `vertical_m` / `crossing_speed_ms` and `bounds`; **`not_reached` "did not reach the runway threshold (stopped 87 m short)", the
  amount read from the row's `reason`, and `threshold_not_bracketed` "ended past the runway threshold with no crossing to measure"** —
  NOT "stopped short": that evaluation event is the opposite, a track that ended beyond the threshold without a bracketing segment;
  a code none of these is shown as the evaluation names it, and the card's title carries the evaluation's own codes). An aircraft
  that was NOT FLOWN reads `not flown — the schedule gave it a slot 2458 s after its earliest arrival · tried for 20.0 s, CPU 18.5 s
  (2 solves, 2 failed, …)` (`not flown — it has no slot (its earliest-arrival solve failed)`; `not flown` in an M1 job); **one
  whose failed sidecar lost its solves (a failure outside the solve, e.g. a casadi error in a re-solve) says "time not recorded (the
  failure lost it)" and has null time fields — never 0 s**. `state.json`'s `perAircraft`
  (`type`, `firstSolveLosses`, `finalLosses`, `landingVsRecordS`, `delayS`, `blockCheckLosses`, `optimizeS`, `optimizeCpuS`,
  `solves`, `failedSolves`) and `timing` (`totalS`, `phases` by stage) are written by `traffic_job.py` (`per_aircraft`, `Progress`),
  documented in `traffic_job_files.py`; **the time and the solves are the SOLVER's** (`scenario_optimization.SolveTime`, one per
  `solve_iaf` call, kept in each traffic sidecar's `solves` — or, for a scenario without a record, in its failed sidecar
  `optimization-traffic-failed-v1` — summed per aircraft, so EVERY aircraft has them); the job's phases give only the stage times.
  `blockCheckLosses` is M2's losses in the block's final check under the job's reading; **the summary's count of the aircraft with a loss left is the number of cards whose `blockCheckLosses` is above 0 — the same numbers, never the readout's own count**. One
  summary line **names the job's inputs first** — `Block 2026-05-21 18:00–18:15 UTC` / `FFL1206, 2026-07-16` (`blockJobLabel`,
  `flightJobLabel`, taken when Start was pressed, so editing the panel afterwards never makes the old result look like a new one) —
  then the outcome counts by plain name; **the aircraft that missed the landing gates, counted and named — a yellow path is always
  explained**; M2: how many arrivals of the block stayed their records, **named in a list under the cards** ("N777 · C172: not controllable (no
  aircraft dynamics model), flew its record" — from `state.json` `stayedRecords`, `{flight_key: {callsign, type}}`, `{}` for M1), the slot delay median /
  largest / over 60 s (**of the flown aircraft only, from `perAircraft.delayS` — the one source the cards read too**), and after the
  block's final check **the aircraft that still have a loss they answer for, by callsign** ("1 aircraft still has a loss … (DAL88)",
  or "no aircraft has …") and **"<n> aircraft with a loss others caused"** (the readout's `not_answered`). Under it **"Total
  12:21 — reading traffic 0:45 · earliest arrivals 3:10 · schedule 0:01 · optimizing 8:02 · evaluation 0:20 · building the scene 0:03"**
  (`timingText`: the job's wall time by stage, in the order they happened); for M2 **"The block's 252 seconds in loss in the
  records: SWA3131 124 · DAL88 100 (not flown) · N123AB 28"** (`blockLossShares`: the catalog rows of the block's arrivals, flown or
  not, so the block card's number adds up to the lines below; the block the job was STARTED for, not the one picked since); under
  the cards, M2's stayed records, one muted line each. A click on a card selects
  that flight (`selectedFlightId`, the camera tracks it). Below, the traffic legend (AV46).
- **Plain outcome names — ONE mapping** (`utils/trafficOutcome.ts`, the Flights table tooltip and the result table both):
  `separated_at_baseline` "separated at the first solve (no re-solve)", `separated` "separated after re-solve", `unresolved` and
  `solve_failed` both "loss left — the best of its solves is shown (fewest losses)" (MD14: the loop keeps the solve with the fewest
  counted loss instants, so the record is the best of its solves in both), `wake_at_fixed_time` "wake loss left
  (landing time fixed)"; by prefix of a failed record's reason: `BaselineFailed: slot solve` "not optimized: its slot could
  not be flown", `BaselineFailed: ETA solve` "not optimized: no ETA", `block failed:` "not optimized: block failed", any
  other `BaselineFailed` "not optimized". The raw string follows the plain name in the row's title text; **an unknown
  string is shown raw** (a made-up name would be a guess). `TRAFFIC_OUTCOMES` is a MIRROR of the constants in `traffic/loop.py`
  (`apps/frontend/python/tests/test_traffic_mirrors.py`, which also pins the block lengths, the settings, the index name).
- **Life of a job** (`hooks/useTrafficJob.ts`): `POST /traffic/jobs` (409 while one runs — the backend is one job at a time),
  then `GET /traffic/jobs/<id>` every 2 s (`TRAFFIC_JOB_POLL_MS`). **A change of mode (the panel is keyed by mode and airport),
  leaving the Optimize task, another airport and a closed page (`pagehide` beacon) cancel a running job and remove the scene** —
  the cleanup of the panel's hook. **Every async continuation (the start's answer, a poll, a cancel's answer) is gated on the
  epoch it began with**; a start, a cancel and the cleanup each take a new one, so a late answer cannot touch what came after
  (a cancel's answer never clears a newer job's scene). **A failed poll never drops the job**: the id is kept, the panel says
  "Connection lost, retrying…" (Cancel enabled), and the poll is repeated after 2 s, 4 s, 8 s, … up to 15 s
  (`retryDelayMs`) until it answers.
- **The comparison layer has a source** (`utils/comparisonSource.ts`): a published category (Evaluate: the selected category
  while the comparison is on) or a traffic job (Optimize: `AppContext.trafficScene`, set by the hook when the job is done and
  cleared with it). A job's files are read from the backend's file route — `<backend>/traffic/jobs/<id>/files/<name>`, the
  base URL ending in `/` — with the index named `comparison_index.json`; the references and neighbours still come from the
  backend's arrival window. The layer then needs no Trajectories switch (an Evaluate option) and draws the job's scene like a
  published one: one window (M1, AV46) or one scene (M2, AV47). **A job source ignores the top bar's runway and the sample count**
  (no filter, no reload: they are Evaluate's) and the panel never changes the runway selector. **When a job's scene has loaded the
  camera flies to it** (`frameTrajectoryCamera` over the controlled aircraft's `sim-` paths, margin 1.2 — a tight view of the scene, the dock covers part of the canvas). `App.tsx`
  reads the comparison layer's error in Optimize.
- **Legend**: the optimized-path entry also explains the off-target colour — "yellow: the optimized path ended off the
  runway-threshold target (failed the gates)" — when the scene has such groups (`statuses` has `offTargetResult`); for a traffic
  category it is said there, under that entry, and not listed again under "Outcome colours".
- **While a traffic scene is shown, Cesium's animation widget and timeline say the scene's REAL UTC time** (`SceneClockLabels`, the
  same condition as the "Scene time (UTC)" readout; `showSceneTimeOnClockWidgets` in `utils/sceneTime.ts`): the animation view
  model's `dateFormatter` / `timeFormatter` and the timeline's `makeLabel` (a method of the widget, not in Cesium's typings; it
  writes every TICK label) are replaced by formatters that give real = scene start + (clock − display epoch) — date `2026-05-21`, time
  `17:47:18 UTC`, tick label `2026-05-21 17:47:18 UTC` — and **the timeline is drawn again with `zoomTo(_startJulian, _endJulian)`**:
  `resize()` returns at once while the widget's size is unchanged, so the tick labels stayed the display epoch's until the user zoomed
  (the real `Cesium.Timeline` is exercised in the test). The widgets' own formatters are put back when the scene goes, the panel
  unmounts or the scene is not drawn — **unless the viewer is already destroyed** (the app's teardown destroys it before its
  components unmount; its widgets are gone and touching them threw into a white screen).
- Not here: a job result is never a category; nothing is written to `public/data` or `categories.json`.

### AV49 · Training in 3D: the heading fan, the procedure's limits of every stage with them, the observed track's switch (2026-10-09)

- **A heading word's FAN** (`scene/trainingEntities.trainingBandFan`): under its judged rows, a fill on the ground from
  the judged track at its first judged row, centred on the word's target track, opening its tolerance to each side, as
  long as the farthest row it judges is from there (`headingBands` switch; it recedes and deepens with the selected word
  as a tube does). It is the one shape the view computes, from the exported target and tolerance: a picture of the band.
  The verdict stays the export's, row by row (red rows) — the band judges the track's direction, not its position, so a
  track that came back on to the target heading after leaving it can run parallel outside the fan.
- **The procedure's limits** (each candidate runway's region inside the FAF and the LPV cone, the W OCS floor of
  FAA Order 8260.58D, the DA and FAF points) are the airport's procedure file `training/procedure_v1.json`
  (`campaign/training_procedure.py`, 2026-11-14), fetched with every set's sample, read once
  (`data/trainingProcedure.ts`: refused unless the set's airport's and candidates') and drawn once
  (`scene/trainingProcedure.ts`) for a prior set (stage B) and a window set (stages C and D) alike, each under its
  own `procedure` switch; a set of the earlier formats (prior v6, window v8) is drawn from the same file, its own
  block unread; the runway in force at the cursor's row of the sentence on screen in the designated colour.
  A stage A set carries none.
- **The observed track's switch** (`trainingLayers.observed`, the first line of every stage's Draw box): the observed
  track and its ground trace, its aircraft at the cursor, window B's moved-start rows, its lines on the read-back charts
  — and the labelled sentence's envelopes and selected-word marks, which judge it (`trainingEnvelopeSwitches`; a
  closed-loop reading's judge its flown path and stay). 3D visibility is per entity: every switch it needs must be on.

### AV50 · Learning (Training): the slider plays, stage D's slider spans the window's scene, the label switches (2026-10-12)

The user's four requests of 2026-10-12, for the Learning task (mode `training`):

- **One switch for the other aircraft of a window (stages C and D)**: Draw "Other aircraft and tracks"
  (`trainingWindowLayers.traffic`) shows or hides each other aircraft's track over the window AND its point at the cursor;
  the old "Their tracks" (`trafficTracks`) is gone.
- **Two label switches, the last lines of every stage's Draw box** (`training/PanelParts.LabelSwitches`, store
  `data/trainingLabels.ts`): "Aircraft labels" — the attitude under the aircraft at the cursor (`useTrainingAircraftLayer`),
  the key of another aircraft and the callsign of another commanded aircraft (`useTrainingWindowLayer`), the live
  executor's clock (`useTrainingLiveLayer`); "Failure labels" — a loss of separation's numbers (`useTrainingWindowLayer`),
  where a flown path ended and how, and the DA check (`useTrainingTrackLayer`). A switch hides the TEXT only: the points,
  lines and aircraft stay. Entities built once per flight keep their label and the switch sets its `show`
  (`scene/trainingEntities.showLabels`); the window layer's points, rebuilt per cursor step anyway, are built with or
  without it.
- **Stage D's slider is the window scene's time axis**, not one commanded aircraft's: a `TrainingSliderAxis`
  (`data/trainingSlider.ts`) carries its stops, end and the clock name, all from its own 0, and `offsetS`, where that 0 is
  on the cursor's clock. The cursor stays the flight time of the aircraft on screen, so every reader of it (bar, charts,
  3D) is unchanged. Stages A, B, C: `sentenceAxis` (as before, offset 0; the slider's default). Stage D: `sceneAxis` —
  from the window's row 0 to `windowSceneEndS` (where the last of its aircraft stops: a recorded one's last row, a commanded
  one's flown or observed track) at the records' 2 s rows, offset = the aircraft's `clockS`; readout "scene t … s"; marks
  on that clock: the aircraft's first predicted step and silence, EVERY loss of the round (`sceneLossMark`, both aircraft
  named). `WindowCursor` clamps to the axis's bounds (`fromS`/`toS` on the cursor's clock), so a change of the selected
  aircraft or round keeps the window's instant even where that aircraft has not joined yet or has ended (its flight time
  then runs below 0 or past its end: the bar and the read-back charts keep their cursor line on their axis).
- **Play / Pause at the slider's left, the speed at its right** (`hooks/useCursorPlayback.ts`; 1–50×, 10× first): it moves
  the cursor along the axis — the exported tracks play; nothing is flown (not the live executor) and no Cesium clock runs.
  The cursor setter takes an update (`setTrainingCursorS((s) => …)`), so a frame adds to what another writer set in the
  same frame (stage D's `WindowCursor` on an aircraft change). Play at the end starts from the axis's 0; the playback
  stops at the end, on another axis (`key`: the flight; stage D's the window, so its aircraft and rounds keep playing), when
  the slider is dragged or keyed, and outside the Training task. At most one cursor step per 33 ms, and at most 0.25 s
  of real time played in one step (a hidden tab resumes where it was). The end is judged when the cursor moves, never on
  a change of the axis alone: stage D renders a newly selected aircraft's axis once with the last aircraft's cursor.

### AV51 · Learning (Training): a model's word carries its probability, drawn in its tick (2026-10-19)

- **What it is.** A sentence a model said — stage B's samples, stage C's and D's rounds — carries `wordProbability`: per
  row, the probability of each column's word ("unchanged" too) in the distribution the model drew it from, the masks and
  the temperature applied (`Speaker.drawn_probability`, kept per flight by `SpeakingLoop.word_probability`); a row given
  to the model (a taken-over aircraft's first rows, multi-aircraft control D232) is null. The executor flies such an
  aircraft from the end of its K given rows, so its flown block starts there: `flownFromRow` = the window's first
  predicted step's + K × (Δ / step), K read as the leading null rows (none when the field is absent); `parseSentence`
  (`data/trainingWindowSample.ts`) refuses any other (2026-11-03, SV15). The closed loop keeps K (`givenRows`; 0 in
  stages A and B), and its replay cycles, envelope rows and words not reached count from the executor's start
  (`closedFlownStartS`, `closedCycleTimeS`, `trainingEnvelopeRow`, `wordUnreached`); the export judges only the words
  after the given rows (the executor's own sentence). Written by
  `instructions/training_files.word_probabilities` (four significant digits, so a small probability never reads 0); read
  by `parseWordProbability` (`data/trainingSample.ts`, one reader for stages B, C and D) into
  `TrainingClosedLoop.wordProbability` and `TrainingReading.wordProbability`; `trainingWordProbability(reading, event)`
  gives one word's. The labelled sentence and the closed-loop reading's have none (null): the labeller says them.
- **How the bar draws it** (`TrainingSentenceBar.tsx`): the band's shading and the header chip (below), and the switch
  "Words | p" (`.training-sentence-label-switch`, after the facts): with "p" every band's label is its word's probability
  (`bandText` → `formatProbability`: three decimals, a power of ten below 0.001; "—" for a row given to the model), with
  "Words" its word; the choice stays across flights, tabs and sets while the bar is mounted (component state), and a
  sentence without probabilities says its words with the switch disabled. The band's tooltip says "the model: said with
  probability p" and the step number's lists "(p …)" after each word; the ⓘ notes tell how to read the shading and the
  switch. The tick at a band's left is the plain 2 px tick in every sentence (2026-10-24, the user: the first picture, a
  3 px gauge in the tick filled to the probability, was "not readable at all" and is removed; frontend design D247).
- **The band and the chip** (2026-10-24, the user; frontend design D246). A model's word band is filled as strongly as
  its probability: `bandFillOpacity` maps 0 → 0.04 and 1 → 0.45 in a straight line (`PROBABILITY_FILL_OPACITY`), never
  opaque, so its label and the rows under it stay readable; selection is the yellow 2 px outline, not the fill. A word
  that no model said keeps the fixed fills (0.16, a correction 0.3, selected 0.4). While a word of a model's sentence is
  selected (`focusRun`), the header has a chip `<column> <word> · p <probability>`, its full reading in its tooltip.
- **Formats.** Prior sample v6, window sample v7 — the field added no new format name (2026-10-24, the user: a field
  only the view draws may be absent from an older set; root CLAUDE.md, frontend design D245). A sentence without
  `wordProbability` is read as not recorded (null) and the bar draws it as a sentence no model said (words, fixed
  fills, the switch disabled), the ⓘ note left out; present, the
  field is read in full (null as a whole is refused). So stage B's `prior_b21_base_val_20261015` (sample v6, exported
  2026-10-15) is shown again without its probabilities. A stage B set with them needs a free-generation readout of
  `ts-prior-free-generation-v5`. Sets in older formats stay listed and are refused by name when opened.

### AV52 · Learning (Training): the sentence bar's header is one line; stage B opens its newest set (2026-10-24)

- **The header.** `header.training-sentence-head` is `flex-wrap: nowrap`; its children are `flex: none` except two: the
  source tabs (`flex: 0 1 auto; max-width: 40%`: they wrap among themselves, and the facts keep a share when they do — a facts basis of 0 alone left the facts 0 px) and `.training-sentence-facts` (`flex: 1 1 0; min-width: 0;
  overflow: hidden; white-space: nowrap`, a 16 px fade mask at its end), which holds the callsign, every chip and the
  live executor's status line. The controls — the cursor readout, Fly, Read-back, ⓘ — are the header's own children
  after the facts, so a long fact is cut and faded and never moves a control to a second line (the user: "从原理上杜绝").
  Each fact's full reading is its tooltip. A new chip goes INSIDE `.training-sentence-facts`; a new control goes after
  it (a test checks that every chip is a fact and every control comes after the facts).
- **Stage B's default set.** `TrainingPriorSession` lists the index's sets reversed and opens the first: the index lists
  the sets in the order they were written (`TrainingFiles.write_set` only appends; an export is never overwritten), so
  the newest opens — and every set written after D238 carries `wordProbability`. Tests open a given set with
  `stageBIndexWrittenLast(id)` (a clone of the Python-written fixture with that set last) (frontend design D246).

### AV53 · Solve: the Optimize tab becomes Solve; the two-tier model flies an edited scene (2026-11-02)

The user's order (2026-11-02): the tab reads **Solve** (the
mode keeps its name `optimize`); a **Mode** (Single | One in traffic | All in traffic) and a **Solver** (Two-tier model
| Optimizer) head the dock (`SolveTaskHeader`). One panel serves both solvers (since SV4, 2026-11-03): the same scene and
edits go to the two-tier model (`/solve/run`, about a second) or to the optimizer (`/solve/optimize`, a job of its own,
one at a time, asked every 2 s: "Optimizer: <phase> · k of n aircraft done · s", Cancel; any change, and leaving the
page by a beacon, cancels it); the optimizer's answer has the same form, every flown aircraft landing on its threshold,
and lists the aircraft it did not fly. The old Optimize panels' multi-aircraft part (`TrafficJobPanel`) is no longer
mounted (design O6), and on 2026-11-03 deleted at the user's word with its backend (`traffic_jobs.py`, `/traffic/jobs`,
`/traffic/scenarios`) and the comparison layer's job source; AV48's job panel is history. The two-tier side (`SolvePanel`, `useSolveSession`, `useSolveSceneLayer`,
`SolveEditor`, client `data/solve.ts`) reads `/solve/*` (`apps/aeroviz_backend/CLAUDE.md`): a line opens on the backend
when the panel is first shown (about 45 s, said in the dock), scenes are the select days' D232 windows of the airport,
the models are named Base / Single-aircraft control / Multi-aircraft control and never by stage, round or artefact. An
edit is in the trained range by default (a turn about the airport reference on a drawn arc, height, speed, entry
±120 s) and free behind a switch ("untrained" / "outside trained range" marks); a pinned runway is a mask on the
runway word. The page draws an edit with the frame projection the scene gives (no mirror of the frame), the observed
rows moved as `moved_signals` moves them. Any change of scene, mode, model, draw or edit drops the answer. After a
solve the viewer clock runs in UTC over the flown tracks; a loss of separation is the failure red, recorded traffic
pink. The page's mode, model and span names are mirrors pinned by `apps/aeroviz_backend/tests/test_solve_page_mirrors.py`.
Since 2026-11-03 (the user; design SV10) the dock is four steps (scene as one line, aircraft read-only, solve, result)
and ONE editor (`SolveEditor`, bottom centre, opened by "Edit initial state…") holds every edit — the start, the runway,
the entry lanes — beside the start as it will fly; a solve collapses it to its header, ✕ closes it, and the globe's drag
handles exist only while it is open. The bottom bar plays nothing in Solve before an answer (`solvePlayable`).
The camera frames into the area the panels leave free (`data-covers-globe` on each panel over the globe,
`utils/globeCover.coveredInsets`, `frameTrajectoryCamera` ``insets``; Fly and Training frame the whole canvas as before);
a landing's label shows from the landing, stacked under earlier ones within 4 km, and takes over the aircraft's own; the
playback follows Auto-replay.
Both solvers say who computes and for how long while they run (to 0.1 s); a Labels switch (step 2's head) hides every
label text on the globe without a redraw.

### AV54 · One lookup of an instant on a track; one pose of a drawn aircraft (2026-11-03)

The user (2026-11-03): the viewer had seven hand-written copies of "find the two points around the clock's instant and
interpolate" (Training `poseAt`, `rowAtTime`, the window's `trackAt`, the live executor's `autopilotFlownAt`, Fly's
`sampleTrajectoryAt` and its orientation callback, the comparison's `interpolateComparisonDeltas`, Solve's playback),
each with its own rule outside the track — "统一一套". Decided by the user the same day: every value between two
points is **linear** (the bank too; a heading the shorter way round); a **drawn aircraft** is nothing before its first
point and **stays parked at its last** after it; a **readout** (a row, a chart value, a state read out) reads its
nearest end.

- `utils/trackSampling.ts` — the one lookup: `bracketAt(times, t)` / `bracketBy(count, timeAt, t)` (binary search; a
  track kept as rows of objects is read by index) gives `{index, fraction}` or `"before"` / `"after"`; the two rules
  `clampedBracket` (readout) and `drawnBracket` (drawn); values `lerpAt`, `lerpAngleAt`, `mix`, `mixAngleDeg`.
- `data/aircraftPose.ts` — what drawing an aircraft needs, ONE form: times, lon/lat, ELLIPSOIDAL height, compass
  heading, path angle (drawn as the pitch), right bank or null (no bank: wings level, said in the label). Each source
  converts to it once where it is read (an MSL height adds its HAE − MSL; a ψ heading becomes compass; a left-positive
  bank turns sign). `poseOf(track, at)`, `poseAt(track, t)` (the drawn rule), `attitudeOf`, `drawnAt`.
  `utils/aircraftOrientation.ts` `poseOrientation` turns a pose into the model's quaternion (moved from
  `scene/trainingEntities.ts`).
- Training builds on it (`trainingAttitude.ts`: `TrainingAttitude` extends `AircraftAttitude` with the attack's reading;
  `trainingPoseOf`, `trainingPoseAt`). Fly's optimized playback draws its attitude through it (`attitudeOfSamples`:
  ψ → compass, bank sign turned) and its readout uses the same lookup (its bank now linear; segment index, thrust and
  commanded load factor stay those of the sample at or before the instant). Solve flies its commanded models along
  `AircraftTrack`s in the attitude its answer carries (AV55).
- What changed on screen: a window's other aircraft and a commanded aircraft between its observed rows and its first
  predicted step stay at their last row instead of vanishing; Fly's playback bank moves linearly between samples;
  Solve's aircraft move and turn linearly between rows and stay where they ended. Every value at a sample point is the
  same as before. Tests: `utils/__tests__/trackSampling.test.ts`.
- Not on it (no track of attitude to read): Fly's live simulator (a pose each frame, `aircraftOrientation` only).
  (Correction 2026-11-04: the CZML layers — Evaluation, comparison, dynamics comparison, Fly's optimized playback — are
  on it since AV56.)

### AV55 · Solve draws Learning's attitude; an aircraft no one controls is a point everywhere (2026-11-03)

- **Solve's attitude** (design 38 SV13, O7): every commanded aircraft of an answer carries `attitude` (`headingDeg`,
  `pathAngleDeg`, `bankRightDeg`, `attackDeg`, one value a point), computed by the backend with Learning's one function
  (`training_attitude.attitude`): the two-tier model's flown rows from the executor's record, its observed rows from the
  observed flight, the optimizer's from its actuators. `useSolveSceneLayer` `flownTrack` reads it (a field of another
  count refused); the page computes no attitude.
- **An aircraft no one controls — one flying its record — is a POINT, never the 3D model, in every view** (the user,
  2026-11-03: "非控制飞机 画成点 这个要统一"; Evaluation already draws points). One look, `scene/aircraftPoint.ts`
  (`TRAFFIC_POINT_PX` 9, a dark outline, visible through terrain; `pointGraphics` is also `trainingEntities.marker`'s):
  Learning's other aircraft of a window (their role's colour), Solve's recorded traffic (a point moved linearly between
  its rows, parked at its last, its callsign until then; `drawnTrack`, which read a heading from positions, is deleted)
  and, while editing in mode One in traffic, the scene's aircraft other than the controlled one (a point at its start in
  its own colour; the same entity turns back into the model in mode All in traffic),
  and a published comparison's recorded neighbours (`applyComparisonTrafficRenderModel`: the observed packet's model
  dropped, a point in the traffic colour; the model budget no longer plans them). The model stays for the aircraft a
  model, the optimizer or a pilot flies, and for a commanded flight's own recorded track (the comparison's white
  reference, Learning's observed track).

### AV56 · Every drawn CZML track goes through the one pose; Evaluation keeps its frame rate (2026-11-04)

The user (2026-11-03): "航迹渲染走我们的函数 注意 evaluation 环境 飞机多的场景要保证帧率". Chosen by the user the same
day: a track is drawn as its WHOLE static line (not Cesium's 300 s trail); in Evaluation every flight is a point and
only the selected flight is the 3D model with its label (the 20-model budget is gone there).

- `data/czmlTrack.ts` reads a CZML packet's `position` (`epoch` + `cartographicDegrees`, HAE as written) into an
  `AircraftTrack` (AV54), refused by name unless whole, time-ascending samples; `czmlPacketsById` / `czmlTrackIn` find
  an entity's packet. A CZML carries no attitude: the heading is the bearing to the next point, the path angle the
  climb over the ground distance to it, no bank (null); a point that does not move keeps the attitude before it.
- `scene/drawnTracks.ts` `drawTracks(viewer, source, tracks)` draws a layer: ONE `PointPrimitiveCollection`, the
  lines — a 1 px line a GL line (`SimplePolylineGeometry`), all of a layer's in ONE `Primitive` (per-instance colour and
  show), a wider one in a `PolylineCollection` (a material of its own — a shared one is destroyed twice when the
  collection goes) —, ONE `scene.preUpdate` loop that moves every point by `drawnAt` and a linear step in precomputed
  ECEF arrays. The entity keeps the camera follow, label, model and pick: its position and orientation are callbacks
  on the same pose (`poseAt` → `poseOrientation`); its CZML `path` and `point` are removed; points and lines carry the
  entity as their `id`. A point is drawn while the source and entity show, the entity is available, and no model of it
  is shown; a line while the entity shows and is available, cut to the availability the caller set (a comparison's
  neighbour cut to the clock, a scene's tracks to their flown spans: AV57; Evaluation sets none, so its lines are
  whole). A first point that only climbs reads level north (no ±90° pitch). The entity the camera follows
  gets an INVISIBLE Cesium point of its own: Cesium moves a following camera only while one of the entity's graphics
  gives a bounding sphere (`CesiumWidget._onTick`), and a point-drawn entity has none (seen 2026-11-04: an M2 record
  point selected, the camera stayed put). `pathCss(entity)` reads the colour the CZML or the layer's colour contract
  put on the path — the colour rules are unchanged.
- Users: Evaluation (`useObservedTrajectoryLayer`: verdict colours, or the CZML's own when a response has none; the
  selected flight gets the model and label), the comparison layer (every source — references, results, recorded traffic
  of a window or an M2 background; a forecast's input window `look-` is its line only; models of references and shown
  results oriented by the pose; `makeStableVelocityOrientation` and `utils/velocityOrientation.ts` deleted), Fly's
  dynamics comparison (each system's model, its line in its path's colour and width) and Fly's optimized playback (its
  model in the samples' attitude, `withSamplesAttitude`: one sample per CZML position, refused otherwise; its trail
  stays the CZML's own static polylines).
- **Lines are 1 px GL lines** (`TRAJECTORY_PATH_WIDTH` = 1, Evaluation and the comparison; the user, 2026-11-04, "改用
  1 像素细线"; Fly's dynamics comparison keeps its 3–4 px lines in the collection). Measured: a collection's polyline
  costs its shader on ~4 vertices a point EVERY frame, shown or not and at any width (1000 tracks, 494,045 points: 43 ms
  at 2 px, at 1 px and with every line hidden; 10 ms without the collection); a GL line is one vertex a point. A 1 px
  line still carries its entity for a pick, but is too thin to hit with the mouse (in the browser, hovering a comparison
  line showed no label; its aircraft still does).
- Frame cost (KRDU Evaluation, `measureRender`: a dev-only probe `utils/renderProbe.ts` on `window.__aeroviz` that
  makes N frames at clock steps — the clock's tick, then the render — and waits for the GPU each frame): 200 flights
  12.5 → ~8 ms; 1000 flights 176 ms (page frozen) → ~42 ms with 2 px polylines → ~10.7 ms with 1 px GL lines (p95
  ~12 ms); a bare globe ~9 ms; an M2 scene ~8 ms.

### AV57 · One display rule a clock; a comparison downloads what it draws (2026-11-04)

The user (2026-11-04): "Evaluation 里 切换或者打开 航迹 都有非常长的一段时间 而且 为什么 optimization 里 reference 的航迹一直存在
但是优化航迹会消失？ 行为要统一 这些都需要优化".

- **One display rule a clock** (`useComparisonTrajectoryLayer`). On a group's OWN clock (a published comparison, an M1
  window) every track is drawn as its reference was: its whole line, its aircraft from its first point, parked at its last
  (AV54; the user's "飞完后停在终点") — a result entity gets no availability (it had its first..last sample, so its line and
  aircraft vanished when it ended while the reference's stayed), a recorded neighbour's availability is the whole clock when
  its record overlaps it (`clipAvailabilityToClock(…, whileFlying = false)`: its line cut to the clock, its aircraft from its
  entry, parked at its end). On an M2 scene's SHARED clock every track shows only while it flies (references AV47, results,
  background: unchanged). The clocks are still made of the packets' spans (`availabilityByEntityId`).
- **The observed CZML carries no attitude** (`generate_czml.py`): the per-sample quaternion stream had no reader since AV56
  and was 70 % of `/trajectories`' bytes and ~75 % of its time. KRDU, 200 flights: 1.7 s + 0.4 s JSON, 13.4 MB → 0.5 s
  + 0.08 s, 4.2 MB (gzip 1.5 MB); 1000 flights 7.4 s + 2.0 s, 66 MB → 1.7 s + 0.4 s, 21 MB.
- **The backend gzips its JSON answers** when the page accepts it (`http_server._send_json`, level 1). Measured in the
  browser before it: 3.75 MB took ~1.6 s to download on the user's network, so a byte saved is time saved.
- **A comparison downloads only the drawn groups** (`data/comparisonFetch.ts` → `POST /comparison/packets`,
  `apps/aeroviz_backend/comparison_packets.py`): the file's document packet and the packets of the drawn groups' entity ids, all
  files at once, aborted when the load is left. Before: every file of the category whole and one after another — KRDU
  `runway` (200 groups drawn of 7540) 155 MB, ~63 s before anything was drawn, 1.0–1.4 s of JSON parse a file on the main
  thread; 50 groups of a 43.6 MB file are 1.1 MB (0.42 MB gzip). The backend reads a file once (1.0 s for 43.6 MB) and keeps
  the last 8 as per-packet JSON text (about their size in memory); a file changed on disk is read again.
- **Measured in the browser** (2026-11-04, the user's network, KRDU): Evaluation 200 flights 4.2–5.0 s → ~2.4 s to drawn,
  a runway switch 2.5–2.9 s → ~2.4 s, 1000 flights 11 s → 8 s (the UI blocked ~0.7 s once); the comparison `runway`
  category ~63 s → 8.5 s with the backend reading its 4 files for the first time, 2.8 s after; no static `.czml`
  downloaded, the index once a category.
- **A comparison's sample is stable** (2026-11-04, the user: "改成固定种子"): `selectComparisonGroups` takes a required
  `rng`; the layer passes `comparisonSampleRng(airport, category, runway)` (mulberry32 over an FNV-1a hash of
  `airport|category|runway-or-*`), so the same settings draw the same groups on every visit — and a smaller count the first
  groups of a larger one — as Evaluation's backend sample does with seed 0 (it was `Math.random`: a new sample a visit).
- **The backend keeps the flights it read** (2026-11-04, the user: "后端按航班缓存"): `GET /trajectories` reads a roster
  once per manifest and a flight once (the last 4000 kept, `apps/aeroviz_backend/CLAUDE.md`): KRDU 200 flights 1.6–2.3 s →
  0.04 s, 1000 → 0.18 s once read; a flight not yet read costs what it did.
- **A category's index is read once for the page** (`fetchComparisonIndex`: the layer, the legend, the flight list's data
  and the summary had each downloaded and parsed it — KRDU `runway` 5.9 MB, four times); the last 4 are kept, so a category
  published again while the page is open is read after a reload.

### AV58 · The PilotPanel serves Fly alone; the single-aircraft optimizer and the worker sessions are deleted (2026-11-04)

Audit D1/D2 of the backend review (the user, 2026-11-04: "d1 d2 … 也做"). Since the Solve view (AV53) the dock showed the
PilotPanel only in Fly (`hidden` in Solve), so its Optimize branch — the target state and its editor, the target gate, the forced
procedure display, the optimizer settings, `useOptimizedTrajectoryPlayback`, `trajectoryOptimizationClient` — could not be
reached; with the backend's `/optimization/run` it is deleted. The panel takes `hidden` only. The runway select names the start
runway (`startRunwayId`), whose RNAV fixes are offered as starts.

**No worker sessions.** The page no longer opens or closes a casadi worker (`workerSessionClient`, the `pagehide` beacon): the
backend starts the comparison's worker at its first run and its idle watchdog reclaims it (`apps/aeroviz_backend/CLAUDE.md`).

The comparison's readout helpers moved to `hooks/trajectoryReadout.ts` (`makeReadoutEmitter`, `sampleTrajectoryAt`), its sample
type to `pilot/trajectorySample.ts`.

### AV59 · Fly flies the Solve optimizer's plant; ten aircraft and their numbers (2026-11-04)

Audit F of the backend review (the user, 2026-11-04: "F 也做 统一 而且页面上可以给出10个比较热门的大中小飞机 供选择；相关参数 …
如果没有 也加上"). Fly had its own dynamics (alpha / load-factor / casadi point masses on hand-written presets A320, B77W,
C172 at MTOW); it now flies the plant the Solve optimizer and the two-tier executor fly (`docs/optimization/optimizer_reference.md`
O14), both runs:

- **Live flight** (`apps/aeroviz_backend/simulation_backend.py`): `LagSimulator` on the type's openap airframe at its maximum landing
  mass. The pilot sets three COMMANDS — thrust as a share of the installed maximum (the panel shows percent, negative = speed brakes,
  flaps and gear), bank (positive left) and load factor — inside the actuators' boxes (±45°, [0.5, 2], [−20 %, 100 %]); the backend
  caps the thrust at the engines' ceiling where the aircraft is (`max_thrust_share`) and keeps the bank command within τ_φ·15°/s of
  the actual bank (the executor's roll rate). The actuators start as the executor's (bank 0, load factor 1, thrust at the command)
  and follow through the lag (τ 1.5 / 2.0 / 0.8 s). A request is read whole before anything changes; every field is required.
- **Dynamics comparison**: the five frames (A fixed ENU, B re-anchored reference, C approx transport, D none, F the optimizer's
  plant) all behind the same actuator lag, the command held (its thrust capped at the ceiling at the start — the panel says so).
  Its runs are kept in `dynamics_comparison_history/lag_openap/`; the earlier point-mass runs stay where they were and are never
  averaged with these.
- **Ten types** (`apps/aeroviz_backend/fly_aircraft.py`): large B763, A333, A306; medium B38M (opens on it), B737, A319, BCS3; small
  E75L, CRJ9, E55P. The dock's **Aircraft card** (`PilotAircraftCard`) holds the type select (grouped by size) and the numbers the
  type is flown by: mass (MLW, MTOW in the title), Vref, wing area, C_L,max, C_D0, k, installed thrust, bypass ratio, and the
  actuators' boxes and time constants — all from `GET /simulation/aircraft`; the page computes none. The type select left the
  start editor.
- **The readout** shows the command as set, the actuators as they are, the thrust in kN against its ceiling, and the lift's load
  factor ("Lift n", below the actual one once the wing stalls). The drawn aircraft's pitch is the path angle (AV42: the point mass
  has no attack angle).
- Removed with it: the Simulation select, the alpha control, the comparison's "load factor only" gate, `useAircraftTypeNames` and
  `utils/aircraftTypeNames.ts` (no user since the traffic job panel's deletion, AV48).


### AV60 · Fly's live flight is drawn every frame on a wall clock (2026-11-04)

The user (2026-11-04: "在 fly 的 simulate 页面 飞机飞的时候 有明显顿挫感 这个优化一下"). The page used to put the aircraft at each answer
of `POST /simulation/step`. It asked for 0.2 s of flight every 120 ms, skipping a tick while a request ran, so the aircraft
jumped about 20 m roughly 8 times a second, at uneven times. It stood still between the jumps, and the flight ran faster than
real time. The backend's step costs 1.5 ms (median of 100 over HTTP, 2026-11-04), so the stutter was the page's.

Now:

- **The aircraft is drawn every frame between the answers** (`hooks/usePilotAircraft.ts`), through the viewer's one pose
  (`data/aircraftPose.ts`, `utils/trackSampling.ts`: linear, the heading the shorter way). The answers are the trail's
  points (each carries its `elapsedS`), converted once to the track form (ψ → compass, left bank → right bank).
- **The clock is `utils/liveClock.ts`.** It runs on wall time from the instant drawn last. It stops at the newest answer (a
  late answer) and runs on from there when the next answer comes, so it never jumps forward. A pause holds it where it is,
  and a resume runs it on from there. A new flight starts at its first answer.
- **The page asks for what the lead misses** (`LiveClock.stepS`; it looks every 40 ms, one request at a time). Whenever
  the newest answer is less than `LIVE_LEAD_S` (0.6 s) plus the longest of the last 8 round trips (`LiveClock.answered`)
  ahead of the drawn instant, it asks for the missing time in 0.2 s steps, at most 1 s. The flight therefore runs at REAL
  time.
  - In the browser on a loaded machine (load 15, 1 GB free; 2026-11-04) an answer took 140–700 ms. With a fixed 0.2 s a
    request and a 0.4 s lead, the aircraft stood still for 100–400 ms and the flight fell to 0.85× real time.
  - Without the round trip, a stretch of slow answers still used up the lead (the review's simulation: 0.79× at
    140–700 ms). With it, the clock test's 60 s stretch of 140–700 ms answers keeps more than 0.97× real time, frozen in
    under 2 % of frames.
  - A command is flown from about the lead on.
- **The trail ends at the aircraft**, not at the newest answer ahead of it. The readout shows the newest answer, at most
  about 0.6–0.8 s ahead of the drawn aircraft.
- **Removed with it:** the trail's coloured segments (`segmentIndex`), which only the deleted optimizer replay set (AV58).

### AV61 · Learning: procedure points in chart symbols, a Runway labels switch, a legend of what is drawn (2026-11-08)

The user (2026-11-08: "在 learning 中增加关闭跑道相关 label 的选项"; "procedure fix 的点画法和代表飞机的点太像了 … 最好用航空业常用的方法
但是不要过度复杂"; "现在的 legend 好像没有和画面信息对上 … 术语应该尽量用航空业通用的 可以参考论文相关的描述"). Before, the FAF and DA points
were 8 px yellow dots (`#fbbf24`) with a black ring — the same look and the same yellow as a window-D moved traffic aircraft
(9 px, `#fbbf24`); the thresholds were 7–10 px dots; the legend listed only stage A's lines and drew the 3D aircraft model as
a dot.

- **Chart symbols, one shape each** (`scene/chartSymbols.ts`, 24 × 24 SVG paths): the FAF is the **Maltese cross** of the
  FAA/ICAO approach charts; the DA point (the missed approach point of an LPV approach) is the **RNAV waypoint star**; a
  runway threshold is a **bar across the runway**. The scene draws them as billboards (`trainingEntities.fixMarker`; FAF and
  DA 18 px, the landing runway's threshold 22 px, a candidate's 16 px; the DA check of the flown trajectory a 22 px star,
  green passed / red failed). The threshold bar turns with the runway's true course: the billboard's `alignedAxis` is the
  local north (east-north-up frame), its `rotation` −course (Cesium rotates counter-clockwise). Aircraft are unchanged:
  commanded aircraft are the 3D model (AV42), traffic is a round point (AV55). The flown trajectory's end and the
  correction instructions stay points (events on a trajectory, labelled).
- **Three label switches, off by default (the user, 2026-11-22)** (`data/trainingLabels.ts`): Aircraft, Failure and now **Runway labels** — the designator at each
  threshold (`useTrainingTrackLayer`, `showLabels` without a rebuild) and the "DA 23L · … m MSL" / "FAF 23L · … m MSL" texts
  (`drawProcedureLimits(…, labelled)`, rebuilt as the procedure layer already is on each change of the runway in force).
- **The legend lists what is drawn** (`components/TrainingLegend.tsx`, takes the `flight`): grouped Aircraft /
  Trajectories / Events / Instruction checks / Runways and procedure; a line only while its switch is on AND the set and
  flight have it (a prior set's procedure; a window set's traffic by role, a loss of
  separation, the other commanded aircraft, a silence, window B's moved start); the procedure points and
  thresholds in the scene's own symbol, the 3D model as an aircraft silhouette (`chartKit.SwatchIcon` kinds `aircraft`,
  `symbol`).
- **Words: the thesis's terms** in the legend, the Draw box and the procedure labels — instruction (not "word"), commanded
  aircraft, surrounding / recorded traffic, observed / flown trajectory, ground track, glidepath, FAF, DA, loss of
  separation; "at the selected time" instead of "at the cursor". Draw box: "Surrounding traffic" (was "Other aircraft and
  tracks"), "Other commanded aircraft" (was "Other commanded tracks"); the prior readout "At the selected time". Every
  text the Learning view and Solve show says **instruction** where it said "word" (the sentence bar, its switch
  "Instructions | p", the read-back window, the dock, the 3D names; the user, 2026-11-08: "word 也改"). Code names
  (`word`, `wordProbability`, `trainingWordLabel`, the CSS classes) and the readers' schema messages (the field `words`)
  keep their names.
- **Only exceptions are marked** (the user, 2026-11-08: the dots "出现的太多 没有信息 又喧宾夺主 尤其在 stage a 的 sets 里"). In
  stage A the closed-loop reading adds most instructions — on a KRDU flight of `closed_loop_v19_20261014` at Δ 2 s, 74 of
  83 are corrections — and the judge holds most. So:
  - the sentence bar draws the judge's verdict dot only for an instruction NOT held (red); a held one has no mark (its
    tooltip and the row's tally say it);
  - the 3D scene and the read-back plan view draw no point for each correction on the flown trajectory (they covered it);
    a correction is the sentence bar's orange dashed band and the time charts' axis tick; selected, its issue point is
    marked like any instruction's, "(correction)" in its label. The legend's "correction instruction" line is gone.
  - **what the corrections answer is on the 3D flown trajectory, by colour** (the user, 2026-11-09: no dots, but nothing of
    the corrections on the path any more). Colouring by "a correction in force" would paint nearly the whole path: on
    KRDU's stage A set (closed_loop_v19, 40 flights) 83 % of the instructions at Δ 2 s are corrections (heading 3,806 of
    4,197, angle 801 of 957; runway, altitude and speed none) and 99 % of the flown rows have one in force (Δ 4 s and 8 s
    the same). So the path is coloured by its lateral distance from the observed track, which the corrections bring back
    (`TrainingClosedLoop.lateralM`, exported per Δ row, not drawn before; Δ 2 s: median 9 m, p90 26 m, p99 62 m, max 144 m):
    its kind's colour within 25 m, light orange `#fdba74` 25–60 m, deep orange `#ea580c` beyond 60 m
    (`data/trainingDeviation.ts` `flownDeviationSteps`, `TRAINING_DEVIATION_COLOR`); a point takes its Δ row's distance;
    past the observed path's end it keeps its kind's colour. The steps are a picture, not a check. The legend lists each
    orange step only while the path on screen has it. A prior set's flown sentence carries no distance (null): one colour.
  - one Cesium line has one colour, and the generic `airLine` (12 callers in five layers) stays as it is: the new
    `trainingEntities.airLineRuns` cuts the line into runs of one colour, each an `airLine` ending on the next run's first
    point (ids `training-flown-track-<k>`).
- **The sentence bar's axis is the time scrubber** (the user, 2026-11-08: the dock's slider is small; the row numbers along
  the top selected a block that meant nothing). The row numbers above the rows are gone (and their faint lines); the
  axis under the rows is `TimeScrubber` (`role="slider"`, "Time"): press or drag anywhere on it moves the cursor, ← / →
  one row, Home / End; its track fills up to the cursor, the knob is the cursor's foot, the labels stay the issue times and
  the end. The cursor is `TimeCursor`: a 1.5 px cyan line with a soft halo and a small cap above the rows — no block over
  the bands. The rows keep their own click: a band selects its instruction (and flies it); the scrubber never selects one.
  The dock's slider (Play/Pause, speed, its marks) is unchanged.

### AV62 · Procedures and the approach view: split by role (2026-11-08)

The user (2026-11-08: "着手优化这两块旧代码", after the frontend review named the Procedures page and the approach view as
the least readable code). A pure move, except the one shared visibility check; nothing the user sees changed.

- **`components/ProcedureDetailsPage.tsx`** (2896 → 808 lines) keeps the page: loading, selection, URL, the focused branch
  and fix. `components/procedureDetails/`: `text.ts` (wording and number formats), `chartKit.ts` (sizes, scales, ticks,
  branch points cut into segments), `markers.ts` (RF and missed-approach marks), `ProcedurePlanView.tsx`,
  `ProcedureVerticalProfile.tsx`, `ProcedureDetailsCards.tsx` (reference links, data notes, focused sequence, focused fix,
  final vertical data, key terms: each reads only its props, the page owns every selection).
- **`scene/procedureSceneEntityRenderer.ts`** (2446 → 367 lines) keeps the branch: order, visibility, entity id tests.
  `scene/procedureEntities/`: `style.ts` (colours, height lifts, id prefixes), `entityKit.ts` (`procedureEntityShow` and the
  entity building blocks), `annotationText.ts`, `widthMarkers.ts`, `segmentEntities.ts`, `protectionSurfaceEntities.ts`.
- **`components/ApproachViewPanel.tsx`** (1158 → 169 lines) keeps the panel; `components/approachView/plotKit.ts` and
  `ProfilePlot.tsx` the plots.
- **One visibility check for a 2D chart element**: `isProcedureElementShown(kind, status, level)`
  (`data/procedureAnnotations.ts`) replaced two identical wrappers that cast `{kind, status}` to a full annotation;
  `procedureAnnotationDisplayLevel` takes only `kind` and `status`.
- Deleted with no caller: `hooks/useWaypointLayer.ts` and the layer key `waypoints`, `utils/procedureGeometry.ts`,
  `utils/procedureObstacleClearanceAssessment.ts` (and their tests). `data/*.test.ts` moved into `data/__tests__/`.
  `useRunwayLayer`'s tutorial steps ("① — Call …") became one header.
- **One distance rule for every procedure chart** (the user, 2026-11-08: "选一个更好的"): `utils/chartDistance.ts` —
  ticks in the 1–2–5 sequence of the unit (… 0.5, 1, 2, 5, 10 NM; the Procedures page used to step 1.25, 1.5, 3, 7.5 too),
  only ticks inside the domain (the approach view drew one up to a quarter step past its end), a distance that rounds to
  zero unsigned ("0.0 NM", "0 m"; the approach view wrote "+0.0 NM"), NM to one decimal, whole metres. The two charts'
  own tick and label functions are deleted.
- The annotation highlight's cleanup checks `isCesiumViewerUsable` like every other layer's (a hot reload with a highlight
  shown went white: `viewer.entities` of a destroyed viewer).

### AV63 · No Chinese on the frontend; the intent registry's text is not shown (2026-11-09)

- **The user (2026-11-09): "禁止前端出现中文".** Seen as the Learning set's intent line "两层模型 · 阶段 A 的 Training 集（v19 /
  v24：现在用的标注和执行器）", from `docs/learning/ts_transformer/experiments/intents.json`. All 113 campaigns of that
  registry are written in Chinese (about 2,000 strings: title, intent, design, each run's and variant's line).
- **The user's choice: the frontend shows none of the registry's text; the registry stays as it is.** Removed:
  - the Learning set's intent line (set chooser, sentence bar notes) and its block on "The set and the experiment"
    (`data/trainingSetIntent.ts` deleted; that section now holds the set's provenance); the chooser's line is a link
    "The set and the experiment";
  - the backend route `GET /experiments/intent` (`http_server.experiment_intent`), which only that view asked;
  - in the Experiments picker: the campaign's title and question, each run's line, the "No intent recorded" note;
    campaigns are headed by their id, the filter matches names, campaign and parameters;
  - the reader's `ExperimentIntent` type and shape check (`airportData`, `check-publication`): an `experiment.intent`
    block in a published `categories.json` is left unread.
- **The publisher still BLOCKS a publication without its registry entry** (ts L27), but stamps no `intent` block
  (`publish_ts_experiment_trajectories.require_intent`). Categories published before keep theirs, unread.
- **Category labels.** The 13 KRDU validation categories of 2026-09 whose variant label was the registry's variant line
  ("失败模式 overshoot", "闭环 none 从 L−1 · B cohort 基线" …; written by the archived one-tier publisher) were rewritten
  in place to the variant's key from the category key (`fail-overshoot`, `lockstep-none-b` …): `label`,
  `experiment.label`, `experiment.variantLabel`, nothing else; the file before is
  `the local backup KRDU_categories.before-20261109.json` (sha256 d993ff2b…); `check-publication --airport KRDU`: 195
  categories, 0 errors. The live publisher's variant labels are written in English by code (`kind_label`).
- Test: the Control panel's experiment card with a Chinese intent block shows no CJK character.


### AV64 · Learning: set kinds by name, a short Start, the models compared in the bar's notes, one post-trained colour (2026-11-14)

The user, 2026-11-14 (branch `learning-start-name`):

- **The set chooser names the kinds, not the stages**: "Labelled" (stage A), "Base Model" (B), "Single Command" (C),
  "All Commanded" (D), every word capitalised; ONE map `TRAINING_SET_KIND_NAME` (`data/trainingText.ts`), read by the
  chooser and the models' comparison. Code and data names (`stageA`, `prior`, `window`, `multi`, stage letters) stay.
- **The start is "Start" / "start"** in the tabs, the statistics rows, the lines and titles (`roundTabLabel`,
  `roundLabel`, `roundName` take only the round). Its model by name (`startName`: "base" or `<campaign> r<n>`) is in the
  sentence bar's notes and the statistics note.
- **The bar's notes (ⓘ) are short**: the set, the flight's facts, one line on what the sentence is (with the reward line
  for several commanded aircraft), one line on how to read the bands (the judge's checks and the probabilities only when
  the sentence has them). For a round of a window set: "Start: … · rounds of … · Compare the models' settings ›".
- **The models' comparison** (`components/training/ModelSettings.tsx`, `data/trainingSettings.ts`), opened by that
  switch: a column per MODEL of the airport — each base model (by its checkpoint's sha256: the prior sets' and every
  window set's base), each stage C and stage D campaign (by its directory's name), and each campaign a published one
  starts from that is not published itself ("r<n> as a start") — in that order; the set's own campaign tinted. Rows in
  three groups, Model / Training / Loss; each row says where a base model's value is read (`trained_settings`:
  ``model`` = `PriorConfig`, ``training`` = `TrainConfig`, ``parameters``) and where a campaign's
  (`campaign_training`: ``settings`` = `Settings` / `MultiSettings` as the campaign reads them, ``loss`` = clip ε and
  KL weight); a learning rate, weight decay, gradient clip and seed are both kinds' own. "—": not a setting of that
  model's training; a row no column holds is left out and named. The keys are a MIRROR pinned by
  `test_frontend_mirrors.py`. A click on a setting or a column says what it is on the line under the table (it wraps
  to the table's width, so a click never moves the layout). It FLOATS above the bar (the bar does not grow), × or the
  switch closes it; only the table scrolls — the panel's head, the model headers (sticky top), the row names (sticky
  left) and the line under the table stay in sight. A row with a value below 10⁻³ writes all its fractions in powers
  of ten (e.g. LR model 3.878e−3 beside 3e−5), to be read against each other. The three indexes (B, C, D) are read only while it is open.
- **The export writes what the comparison reads** (2026-11-14): a prior set's ``model.settings``
  (`prior.checkpoint.trained_settings` of its run's ``config.json``, `run_config`); a window set's model ``settings``
  as the campaign READS them (`asdict(Settings(**record))`: a setting added after the record has its default, e.g.
  stage C's ``data_weight`` 1.0), ``loss`` ({``clip``: `post.loss.CLIP`, ``kl_weight``: `StageExport.kl_weight` — stage
  C's `KL_WEIGHT` 0.04, its round passes none; stage D's setting}), ``startCampaign`` (null, or the start campaign's
  directory, stage, settings and loss) and ``base`` (prior, checkpoint sha256, settings): `window_training_export.
  model_training`. These are new fields only the view draws (root CLAUDE.md): a set written before them reads as not
  recorded ("Not recorded in their sets" under the table). Titles name no stage (A: the reading rule…, B: "base model
  (…)", C/D: "windows · rounds …").
- **The published sets were given these fields in place on 2026-11-14** (the user's choice: no flight flown again):
  `data/archive/training_heads_20261114/add_head_fields.py` — 85 files (65 samples of B/C/D, 20 indexes) at the five
  airports; each refused unless it was the export's exact text and its new entry differed only in title and model;
  a window set's settings are its OWN recorded snapshot read through its campaign's settings class (D303's record has
  moved on to 48 rounds since its sets recorded 36); originals in
  `the local backup training_heads-20261114/` (SHA256SUMS). A second run changes 0 files.
- **Stage C's and stage D's rounds are one colour** (post-trained, `#a3e635`): the kind `multi` (raspberry) is deleted,
  `roundKind` takes no stage.
- **Only the closed-loop reading's flown path is coloured by its distance from the observed track** (AV61):
  `flownDeviationSteps(flight, closed)` is null for a model's own sentence (a base sample, a round) — it has no
  corrections and departs from the record by design — so its path is its kind's colour throughout, as its aircraft is.
  The legend reads the same function.
- Tests: `trainingSettings.test.ts` (values from the export's fixtures, columns by checkpoint / directory / start,
  rows, not recorded, differs, refusal), `ModelSettings.test.tsx` (read only when opened, the own column marked, a click
  says and a second clears), `test_frontend_mirrors.py` (every compared path is a field the export writes), the
  export tests (fixtures regenerated: `AEROVIZ_WRITE_FIXTURES=1`), `trainingDeviation.test.ts` (a
  round has no steps), the label and colour expectations of the Training tests.

### AV65 · Learning shows what the data says, not how it was made (display audit, 2026-11-14)

The user's five-task display audit (`39-display-audit.md`, items DA1–DA9 and Q1). A set is NAMED from its data
(`data/trainingSetNames.ts`): labelled "Instructions v19 · train + select days", a base model's
"prior_holdout_b2/A/s1337 · val days", a window set's "Round 19 · drawn windows · select days"; two of a kind with one
name are told apart by the run they were made from; the ID only in the bar's notes and on the details page ("Set <id>,
made from the campaign …" — a run by its directory name without its date, `runName`, never a path). One rule for a
flight's name from its key (`utils/flightKey.callsignOfKey`): window traffic, losses and the bar's chips say a
callsign (and runway), never a `flight_key`. A loss's kind and a readout's loss pairs are words
(`TRAINING_LOSS_KIND_TEXT`, `TRAINING_LOSS_PAIR_TEXT` in `trainingText`, mirrors of `traffic_scene.separation` and
`multi.census`, refused by name at the parser). A word's label says its column itself (`trainingWordLabel`: "heading
+15° …", "level flight"), so no caller prefixes the column. No decision IDs or stage letters in shown text; the base
model is "the base model", never "the prior"; the details page is "Learning details" (`TRAINING_DETAILS_TITLE`); the
Draw boxes are "Draw"; the empty and loading states name no path or command. Texts the backend or the export write
(a readout's problem, a cohort's `drawnFrom`) are the audit's backend items, not changed here.
Tests: `trainingSetNames.test.ts`, the Learning component tests.

### AV66 · One typeface at the root; a developer view behind `?dev=1`; Procedures in words (display audit, 2026-11-14)

The display audit's items Q3, DA19–DA24 (`39-display-audit.md`). **The app's typeface is set once, on `body`**
(`index.css`, top): nothing set a root font, so every text a panel did not style itself was the browser's serif default
(the Evaluate dock's evaluation card); form controls take the family by `font-family: inherit` (they inherit no font by
default and were Arial), each keeping its own size; a monospace block sets its own. Small uppercase section labels are
the app's style and stay. **The developer view** (`utils/appUrl.ts`): `?dev=1` in the search or the hash query
(`appSearchParams` reads both, the search first) shows what users do not see — Procedures' Debug display level
(`procedureDisplayLevelOptions`, the panel and the details page) with its "3D status" counts and debug notice;
`navigateWithinApp` and the details page's own URL keep it (`keepDeveloperView`). **Procedures say their data in words**:
a fix's kind, a final's vertical basis, a procedure family (`formatFixKind`, `formatVerticalBasis`,
`procedureFamilyName`; an unnamed value refused by name), final-approach surfaces by the criteria's names ("Built:
none", "Not built: RNP AR final template"); a leg's role is shown only when it differs from its endpoint label;
"MAPt" everywhere; the CIFP cycle only once read. **A count and its noun** are `utils/countText` ("1 runway", "2
losses"; the top bar's "23R · 40 landings"). The top bar's airport select is as wide as its longest name.
Tests: `appUrl.test.ts`, `countText.test.ts`, `procedureDetails/__tests__/text.test.ts`, the Procedures and top-bar tests.

### AV67 · The Evaluate sidebar: layered, short, nothing said twice (the user, 2026-11-15)

The user: "信息要有层级 要简洁 不能重复 … 不要有 evaluation notes这种设计 … info icon应该只解释通用信息 不要和任何实验挂钩
实验目的不需要展示". Frontend only; no data was written again for it.

- **The panel** (`ControlPanel`) holds the controls: the source, the result picker (or the experiment browser and its
  split), the sort, the sample count and the colour keys. It shows no copy of a run's rows (the browser's detail pane
  has them) and no numbers: the recorded tracks' key is the "Landing check" filter and three colours, without counts or
  explanations.
- **The Evaluation card** (`EvaluationSummary`) is titled "Evaluation" and does not repeat the source or the result's
  name (the picker says both). Its head holds the rows a reader looks at first (the outcome: flights or trajectories,
  solve rate, landing rate, pass rate; then ADE, FDE, arrival-time error); everything else is folded in groups
  ("Accuracy", "At the threshold", "Timing", "Kinematics (p95)"), each row said once: the pass rate holds the verdicts
  (no counts of successful / failed beside it); a pass on another runway is in the landing rate where one is shown,
  else one row of its own.
- **No notes block, no ⓘ.** The card's ⓘ of general definitions was deleted on 2026-11-23 (the user: Details says it,
  beside each entry, AV83).
- The Details window keeps its titles ("… Evaluation Report") and the result's name in its subtitle.
- One word for one thing: the outcome colours read "Pass", "Pass on another runway", "Fail", "Indeterminate" for a
  model's and the optimizer's tracks alike; a pass rate shows its count ("60.0% · 6/10") wherever the card has it (the
  recorded flights' threshold-crossing share has none: the backend's summary carries the rate only); the base model's
  test tracks are named "Base model", as short as the baselines beside it.

### AV68 · The Learning sidebar: layered, short, nothing said twice (the user, 2026-11-15)

The user: "用同样的原则 把 learning 模式也过一遍" — AV67's rules applied to the Learning dock (`TrainingPanel` and the
four sessions). Frontend only; no data was written again for it. Supersedes AV33's header ⓘ.

- **Three levels, top to bottom, the same for every set kind**: the set — "Kind" (was "Sets of", its long tooltip gone),
  "Set", the chosen set's whole name (DA28; a SMOKE tag before it) and ONE line, "Landed" with the set's sentences that
  landed by sentence kind (Δ, sample, round), which opens the details page on the statistics; the items — a "FLIGHTS" or
  "WINDOWS" heading over the list; the item on screen — one plain line each, item before sentence before selected time
  ("The window", "This round", "This aircraft"; "This sentence", "At the selected time"), opening nothing; then the slider
  and the Draw box.
- **One way to the details page** (`TrainingDetails`, its first section now titled "The set"): the set's "Landed" line,
  and the sentence bar's notes ("The set ›"). The header ⓘ, the "The set and the experiment ›" link and the readout lines
  that opened the page are gone; the set-level readouts ("Flown flights", "Sentences", "Rounds") became the "Landed" line.
- **The header ⓘ is general** (`training/LearningGlossary`, the shared `NotesToggle`): the set kinds the chooser offers,
  then the terms of the kind on screen (labelled sentence, closed loop, Δ, sample, round, window, what the list's
  "n/m landed" counts, landed, DA check, go-around, reward, loss of separation, silent) — never one set or experiment.


### AV69 · Learning's trajectory comparison, and one colour per flown sentence (the user, 2026-11-15)

The user: "如果一个窗口（单机窗口也算）有多个可能的模型输出 那么要有一个航迹比较模式 … 在这个模式下 只显示航迹 词的envelope
默认隐藏（但是关闭这个模式后恢复到用户本身的选择）但是也要能打开 下方词条栏目不影响 还是只显示选中的那个"; then, on the first
version's two colour schemes: "不同种类 每一个是一个大的色系 然后色系内颜色 也要是有足够区分度的颜色 不同种类的色系 反而可以比较
相近 或者就用同一个色系 … 这个开关应该放在下方词栏里选择round的右边一个switch就行 名字就是compare".

- **One colour per flown sentence, from its kind's family** (`TRAINING_SENTENCE_FAMILY`, read only through
  `trainingSentenceKind.sentenceColours`): closed loop teal–cyan, base model magenta–violet, post-trained lime–green; the
  n-th flown sentence of a kind on an item (the bar's tabs in order) takes its family's n-th colour, the first the kind's
  colour of before (AV64), cycling after five. Within a family every pair is ≥ 9.5 OKLab ΔE apart on the bar's surface;
  none is the selected word's yellow, the failure red or the observed white. The same colour everywhere: the bar's tab
  swatch, the 3D flown path (`flownSentenceColour(selection, Δ)` over `flownOutputs`), the flown aircraft, the read-back
  charts, the legend, the statistics table's swatch and the comparison. (A closed-loop reading's path keeps its deviation
  steps' oranges, AV61.)
  The bar colours its tabs from the same list (`flownOutputs`, by tab id), so a tab and its 3D line cannot differ.
- **The switch**: "Compare" (`role="switch"`) in the sentence bar's head right of the tabs, offered where more than one
  tab is flown: a Labelled flight's closed loop at each Δ; a Base Model flight's closed loop and samples; a commanded
  aircraft's rounds (Single Command, and All Commanded for the aircraft selected).
- **On** (`data/trainingCompare.ts`, `hooks/useTrainingCompareLayer`): every flown sentence of the item is a 3D line in its
  tab's colour, the one the bar reads 4 px, the others 2 px; the bar's tabs are its key. The selected sentence's own path,
  end and DA point (the track layer's `flown` entities) are hidden meanwhile; the legend says "compared trajectories".
  The observed track, the traffic and the aircraft stay as the user set them.
- **Envelopes hidden by default, the user's choices kept apart**: heading bands, altitude tubes, other candidate runways,
  procedure limits and the loss of separation are off at each start of the mode; their Draw switches still turn them on,
  which sets the mode's choice (`trainingCompare.layers`), never the user's own — leaving the mode shows the user's own
  again (`useDrawnTrainingLayers`, `useTrainingPriorLayers`, `useTrainingWindowLayers` read through `comparedLayer`).
- **The comparison is the one way to see an item's other flown sentences**: Draw's "Other sentences" (Base Model) and
  "Other rounds" (Single Command / All Commanded), thin lines of the others beside the one on screen, are DELETED with
  their switches, layers and legend lines (the user, 2026-11-15: the comparison draws the same sentences in the same
  colours).
- The sentence bar's rows are unchanged: they read the selected sentence only.

### AV70 · A loss scene in Evaluate: the responsible aircraft red from its loss (the user, 2026-11-15)

The user, on the qualitative cases' sets of D308 round 9: "reference 依然是白色 但是在 loss separation相关场景中 失去间隔后画成
红色 模型预测的航迹 成功的绿色 失败的红色"; "loss separation 中 非主角的控制航迹用淡绿 observed 航迹用灰色"; asked whether a
failed responsible aircraft keeps red ("verdict 优先") and whether an index written before the field may lack it ("允许：缺字段 =
没有 loss", for this one field).

- **The data**: `set_records` (records v2) writes beside each category's records ``lost_separation.json`` — each record's
  first loss of separation its aircraft answered for (``answering`` of a loss of its window's round), in s after the
  record's anchor, or null; the publisher passes it (``--lost-separation``) and the comparison builder stamps it on every
  group of the category as ``lostSeparationS`` on the group's clock (+ ``anchorTimeS``, as the states). Another category
  has no such field; an index written before it reads as no loss.
- **A loss scene** (`utils/comparisonLoss.ts`) is an index with one group whose ``lostSeparationS`` is a number — the
  whole index's, whatever the runway selector or the sample draws (the legend's too). In it: the observed tracks
  (references) grey `LOSS_SCENE_REFERENCE_COLOR`; a responsible aircraft's forecast in its verdict colour up to its loss
  and red (`LOSS_AFTER_COLOR`) from it, verdict first (a failed one is red throughout); every other commanded aircraft a
  pass light green (`LOSS_SCENE_OTHER_PASS_COLOR`), a fail red, another runway's pass sky blue. Any other index draws as
  before (reference white, pass green, fail red).
- **The line changes colour once** (`scene/drawnTracks.ts`, `TrackLine.after`): two lines meeting at the loss, the second
  picked as `{entity, part: "after"}` (a pick on it selects nothing), both shown and hidden with the entity. The point
  keeps the line's first colour.
- **The legend** names "Pass — not responsible for a loss of separation" and "After the loss of separation it was
  responsible for", and draws the reference swatch grey.
- **The loss on the record** (the user, 2026-11-16, on a "recorded traffic loses separation" case whose observed tracks
  stayed grey: "相关两架都变红"; "缺字段 = 真实记录没有失去间隔", for this one field; every qualitative case set
  republished): the qualitative cases write ``recorded_losses.json`` (each commanded aircraft's first loss on the records,
  R101); `set_records --recorded-losses` (records v3) puts it on each record (``recorded_lost_separation.json``, the same
  clock as ``lost_separation.json``); the publisher passes it (``--recorded-lost-separation``) and the builder stamps it as
  ``referenceLostSeparationS``. A group with a number makes the index a loss scene too; its observed track (entity id =
  the group's key) is grey up to the loss and red from it, every aircraft in the loss on the record (both of a pair of
  commanded aircraft). The legend adds "Recorded flight — after its loss of separation".

### AV71 · "Thick tracks": every Evaluate trajectory wider, by one switch (the user, 2026-11-16)

The user: "evaluate 左边栏 前端加个功能 加个开关 打开后可以把航迹画粗一些".

- **The switch**: "Thick tracks" in the Evaluate panel's trajectory options, below the sample count (`ControlPanel`,
  `AppContext.thickTrajectories`, off by default, not kept across a reload). It acts on Ground Truth
  (`useObservedTrajectoryLayer`) and on every comparison source (results, references, traffic:
  `useComparisonTrajectoryLayer`); Fly's dynamics comparison keeps its own widths.
- **The width**: on, every line is `TRAJECTORY_THICK_PATH_WIDTH` (3 px); off, each track's own (`TRAJECTORY_PATH_WIDTH`,
  1 px). A line wider than 1 px is a `PolylineCollection` polyline (WebGL draws GL lines 1 px only), so with many
  tracks the frame rate falls (AV56: 1000 tracks 43 ms a frame against 10.7 ms) — the sample count is the reader's lever.
- **No reload**: `TrackDrawing.setLineWidth(px | null)` builds the layer's lines again at the new width (the points,
  entities and loop are kept; a line changing its colour at a loss keeps its two parts, AV70); a removed layer stays
  removed. A layer drawn while the switch is on is drawn at once at its width (`drawTracks`' ``lineWidthPx``).

### AV72 · Procedures draws the LPV W OCS the masks use, from the procedure file (architecture review 1.8, the user 2026-11-20)

Before: the Procedures view drew LPV/GLS "W/X/Y" surfaces it estimated itself (`GPA_TCH_DEBUG_ESTIMATE`: the LNAV outer
width × 1 / 1.25 / 1.5 along a GPA/TCH line), labelled "LPV W" though its angle and origin were not the W OCS the
procedure masks and the thesis use (`simulation/vocabulary/masks/procedure.py`, 8260.58D 3-4-4). Now an LPV final's W
surface is the airport's procedure file (`training/procedure_v1.json`, `training_procedure.procedure_block`): its floor
along the course is the centerline, the region's two sides at the floor's height the ribbon (`buildWOcsSurface`, a
MIRROR of the exporter's point layout; its straight edges miss the floor's bend at the origin by ≤ 2 m). The file is read
once per airport (`loadAirportWOcs`, by the Procedures loader and the details page); runway `RW05L` is the file's `05L`.
An airport without the file (no Training sets) or a runway it does not hold has no W surface, said by an INFO diagnostic;
GLS and the X/Y surfaces are not built (they stay listed as missing in the final-surface status). The surface is a
protection surface (`PROTECTION` level), drawn at its height (MSL, as every Procedures surface), not lifted; its 2D
profile line shows from the same level, the segment debug labels only at `DEBUG`.


### AV73 · The wind in 3D, and Fly's wind (the user, 2026-11-20)

The Layers switch **Wind** (default off; also "Show wind in 3D" in Fly's Wind card) draws the wind as drifting
streaks (`wind/useWindLayer.ts`, one `BillboardCollection`; particles `wind/windParticles.ts`): five heights
(`DRAWN_HEIGHTS_M` 300 / 900 / 1,500 / 2,400 / 3,600 m MSL, drawn at that height as HAE: ~30 m off, stated), 260
particles each over a 32 km disc around the airport, moving with their height's wind 60× sped up, a comet image turned
along the wind and foreshortened by the line of sight by hand (a billboard faces the camera), coloured by speed on one
scale (0 cyan → 30+ m/s red) shared with the legend. The legend (`WindLegend`, bottom left of the globe) gives the time,
each height's wind (arrow, FROM direction, speed) and the scale. The page interpolates no wind: a recorded profile is
the backend's (`GET /wind/profile?airport=&utcS=`, every grid height, null where unknown; `wind/windData.ts` keeps the
drawn heights, refuses an answer without one, asks once a minute of shown time and keeps the last 240). Which wind
(`WindScene`, a leaf): **Fly** the flight's (`wind/flyWindStore.ts`, now `wind/windStores.ts`, published by the panel: none, the set wind at
every height, or the recorded wind at the flight's UTC); **Evaluate** the recorded wind at the SELECTED flight's UTC —
the Evaluate clock is a fixed epoch at every track's first reception, a track ends at its landing, so UTC = the key's
landing time − its duration + the clock's time since start (`flightUtcS`); no selection, no wind. Learning (no clock)
and Solve draw none. **Fly's Wind card** (`PilotWindCard`): No wind (= the page's wind switch off, AV77) | Set (from °,
m/s ≤ 60) | Recorded (a day of `GET /wind/days` and a UTC start; disabled at an airport without a field); the reset
sends `wind` (`PilotWindSetting`); the live panel shows Airspeed, the wind where the aircraft is (from, speed), head/
cross on the heading and ground speed/track (`snapshot.wind`, the backend's `format_wind`); a comparison playback flies
no wind and shows none (`wind: null`). Screens checked in headless Chrome 2026-11-20 (KRDU 1 May 12:00 UTC: the
easterly below 1 km and the westerly above read at a glance).
**Fly's plant is the executor's C++ plant** (the user, 2026-11-20: casadi is only the optimizer's flight model;
`simulation_backend` steps `executor.airframe_plant`): its row holds the ground velocity, the page's state the air
velocity (`ground_row` / `air_state`), the wind held over each integrator step as the executor holds it over a cycle. In
still air it ends 1e-9 m from the optimizer's `LagSimulator` after 1 s (`tests/test_simulation_backend.py`); the
comparison playback (`compare_lag_dynamics`) still flies the casadi models it compares.

### AV74 · An air-referenced Training set, and the page's wind switch (the user, 2026-11-21)

A set whose vocabulary says `wordsFrame: "air"` (written only under an air-referenced spec; absent = `ground`, the
spec's own rule) has words in the air: a heading word says `headingDeg`, a speed word `iasMps` (indicated airspeed), and
every observed and flown track — and a live answer's track — carries an `air` block (heading, IAS, wind east/north at
each point; `training_sets.air_payload`). The reader turns each track into the values the words are judged on
(`wordFrameOf`: `wordHeadingPlotDeg` on the track's branch, `wordSpeedMps`, `wind`); the heading and speed charts plot
those, their captions say heading / indicated airspeed and the wind at the cursor (`windText`: from °, m/s). A ground
set reads exactly as before. **The wind switch** (`AppContext.windOn`, `WindSwitch` above the layers, on by default) is
sent as `windOn` with every live flight (stages A–D) and every Solve two-tier run; a switch drops Solve's answer. Off,
the backend flies an air set's segment, from the word on, in its field made calm and does not hold that to the export (AV81):
the answer's `wind.comparedWithExport` is false and the status line says how far off the stored path it is; the reader refuses an answer flown under the other
switch. Solve off gives the speaker's wind inputs, the masks and the executor no wind (a ground line: no change).

### AV75 · One wind switch, the wind panel in the right column, Evaluate's smooth follow (the user, 2026-11-22)

**One wind switch.** `WindSwitch` (Camera panel, above Layers; a sliding switch "Wind", `role="switch"`) is
`AppContext.windOn` and nothing else: on, the wind input is sent (AV74) AND the wind is drawn with its panel; off,
neither. The Layers chip "Wind" (`layers.wind`) and Fly's "Show wind in 3D" are deleted; default on (AV74's default),
so the wind is drawn by default. In Fly the switch is also the Wind card's "No wind" (one variable, AV77).
**Every task draws a wind** (`WindScene`, AV73 otherwise): Fly and Evaluate as AV73; **Learning** the recorded wind at
the flight on screen at the selected time (`entryTimeUtc` + the cursor's flight time, `trainingUtcS`), a minute at a
time; **Solve** the recorded wind at the scene's takeover time (`t0Utc`, published by `SolvePanel`,
`wind/windStores.publishSolveSceneTime`), with an answer on the clock at the clock's UTC. The backend needed no change:
the live segment and `/solve/run` already take `windOn`, `/wind/profile` serves every airport with a field.
**The wind panel** (`WindPanel` → `WindLegend`) is in the right column under the Camera panel (`InspectorColumn`); the
Procedure panel is in the grid area under the column (`ops` under `hud`), so the wind panel is always above it. It
collapses with the inspector. The footnote is at most two lines (CSS line clamp; the text is its title): "Heights MSL ·
streaks 60× real speed", and for the recorded wind "· Source: NOAA MADIS ACARS, netCDF" (W1: the MADIS hourly ACARS
netCDF files, `fetch_madis_acars.py`; the field `simulation/wind/field.py`).
**Evaluate's follow** (`scene/smoothFollow.ts`, from the Flights list; corrected 2026-11-22 after the user's test):
Cesium's tracking as in Fly, of an anchor on the row's aircraft (the entity of the drawn layer the rows come from,
`trajectoryDataSource`, whose position moves with the clock). Tracking starts only once the anchor has a position (the
aircraft's at the clock's time). Its `viewFrom` is a `ConstantProperty`: 3 km from the aircraft on the camera's heading,
at its pitch held to −60…−20° (east-north-up, the anchor's tracking frame), whatever the camera's distance before; the
camera looks at the aircraft from the first tracked frame, then orbit and zoom are the user's. The anchor is the
aircraft's position plus a gap that is zero but after a step > 1.5 km in one frame (a scrub, a loop), which then decays
with τ = 0.6 s wall time. Any other `trackedEntity` (another row, Reset view, a reload) ends it.
**The first version's bug** (camera "from space", aimed wrong): its `viewFrom` was a `CallbackProperty` returning a
value without writing into ``result``. `EntityView.update` reads ``viewFromProperty.getValue(time, this._offset3D)`` and
uses `_offset3D`, which stayed zero; `updateTransform` then restores the camera's saved WORLD position as an offset in
the entity's frame (``saveCamera``) and `lookAtTransform(transform, undefined)` sets no offset: the camera sat ~6,400 km
from the aircraft, its direction a world vector read in the local frame; the range easing then pulled it in. Also,
tracking was set before the anchor had a position (Cesium waits for one, so harmless, but now never done).

### AV76 · Play in the sentence bar, one playback for two buttons (the user, 2026-11-22)

The user's order: in the Learning view's sentence bar at the bottom, a Play button left of the progress bar (the time
scrubber). `TrainingSentenceBar`'s `ScrubberPlay` puts the cursor slider's own button (`training/CursorSlider.PlayButton`:
the same look, `aria-label` Play/Pause, `aria-pressed`, the title "Play the tracks from the cursor at N× (no flight is
computed)") in the bar's gutter, left of the scrubber's track, on the bar's axis (`sentenceAxis`, the flight's clock, in
every stage). It is AV50's playback, not a second one: **`useCursorPlayback` keeps ONE playback and ONE speed in its
module** (`useSyncExternalStore`), so both buttons say Pause while either plays and either pauses it. The hook that
started the playback owns it: its axis gives the start and the end (Play at the end starts from 0; the playback stops at
the end), and only it moves the cursor — two buttons never play twice as fast. Stage D's slider plays the window scene's
axis, the bar the aircraft's flight axis. The speed is the one chosen at the slider's right (1–50×, 10× first); the bar
has no speed control. The playback also stops when the user takes the bar's scrubber (`stopCursorPlayback`), when the
owner's axis changes or it unmounts, and outside the Training task, as AV50.

### AV77 · Fly's "No wind" is the page's wind switch: one variable (the user, 2026-11-22)

The user's order: in Fly the Wind card's option did not turn the wind layer on or off; the two must be bound both ways
and behave the same — not by a binding in the view, but by being THE SAME VARIABLE. **`AppContext.windOn` is the one
on/off of the wind, in Fly too.** The card keeps only the wind it would fly when on: `chosenWindKind` (Set | Recorded,
never none; Recorded until the pilot chooses), the Set values and the picked Recorded start (`wind/useFlyWind.ts`). The card's
kind and the reset's `wind` are derived where they are read (`windSetting`): `windOn` false → `{ kind: "none" }`;
else the chosen wind. "No wind" on the card calls `setWindOn(false)`; "Set" or "Recorded" `setWindOn(true)` and
records the choice; the Camera panel's `WindSwitch` only sets `windOn`, the same in every view. No effect syncs two
states, so nothing can oscillate. Rules: on with no Recorded start picked, the start is noon UTC of the airport's first
recorded day; at an airport with no recorded wind a chosen Recorded flies the card's Set wind and the card shows Set (the note
says why); while the days load or could not be read there is no wind to fly yet, and Start and Reset wait (AV82).
A change of the airport clears the picked start (a recorded wind belongs to its airport) and keeps the chosen kind.
A change during a live flight on its way (AV78), from the card or the switch, waits for the next Reset (`awaitsReset`, AV73): the live
flight flies the wind of its reset. Because `windOn` is on by default, Fly now opens with the recorded wind (formerly
No wind), and a switch set in Fly holds in Learning and Solve, as the switch always did between views.

### AV78 · Fly's wind after a Reset, and the flight history (the user, 2026-11-22)

**The wind after a Reset.** A Reset opens a session at 0 s that flies the wind of the reset; the wind layer and panel read
that wind, so after a Reset neither the Wind card nor the page's switch changed what was drawn (a Reset in still air: no
wind could be shown at all). The user: the wind is an input, after a Reset it can be changed as after End, and by the card
or by the right panel's switch the same. Now `useLiveFlight` derives it: a session that has not moved (not flying, 0 s) whose
wind differs from the one set is no live flight (phase `leftAtStart`; every reader asks `isLive`) — the aircraft, readout and
End go as after End, the START marker shows the start, the wind layer draws `windSetting`, and Start resets with it. The
wind set back, the flight at its start stands again. No effect, no second path: the card and the switch only set
`windSetting`. A flight on its way (flying, or paused after 0 s) keeps its wind until Reset. A Reset pauses the flight
before it asks (a step between the reset's answer and the pause had flown the new flight).
**The flight history.** The list "Flight history", above "Compare dynamics": the last three flights that moved and are
over (End, Reset, a new start after an input edit, Compute), each with a checkbox for its whole path in 3D
(`PilotFlightHistory`; the list is the comparison's, `TrackVisibilityList`), its number, type, duration (to the newest
answer, up to ~1 s past the drawn aircraft) and wind. Kept by the page: a reload or another airport empties it; other
tasks draw none of it.

### AV79 · Learning: the newest set opens; a word not flown says why (the user, 2026-11-22)

Single Command opened the index's first, oldest set, made from `instruction_language/v19_20261014`, which the disk cleanup
of 2026-11-19 had deleted: each word asked for was a 500, and the bar said only "not flown" (the reason in its tooltip).
**Order.** `trainingSetNames.newestFirst` (an index lists its sets in the order they were written) orders the chooser of
every kind and gives the set opened first. **Reason.** The bar's line is "not flown: <reason>", `autopilotFailureText`
(of the failure's kind, AV82): the backend's own words for a refusal; "the backend refused this set" where they hold a path; "the data this set was flown
with is deleted" for a missing file; "the backend failed" / "the backend did not answer" / "the answer cannot be read" else.
The whole problem stays in the tooltip.
**Rule for a cleanup**: an instruction or executor artefact is read by every published set made from it (`source.instructions`,
`source.executor`): look there before deleting one.

### AV80 · Learning 3D: a solid line is a track, a filled point an aircraft (the user, 2026-11-22)

- **A loss of separation** (`useTrainingWindowLayer.drawLosses`): a dashed red line, a hollow red ring (`chartSymbols`
  `loss`, its hole just the aircraft's point with its outline: 13 px) at each aircraft's place — they were filled red points, read as
  aircraft. Until then dashed meant "no commanded aircraft answers for it" (D145); that loss is now thinner (2 px for 3) and
  at opacity 0.55.
- **The end of the flown trajectory** (`useTrainingTrackLayer`) has no mark, only the outcome's label (the user,
  2026-11-22): the line ends there. It was a filled point, read as the selected aircraft at the loss, then a hollow square.
- **The OCS floor** (`scene/trainingProcedure.ts`; not the glidepath, which is above it) is a translucent purple surface: the
  floor's height at the region's two edges (`floorRows`, one polygon per pair of rows: one for the whole final was up to 4 m off; shared with the Procedures view's W surface, AV72), opacity 0.6 for
  the runway the masks act on and 0.3 for the others (at 0.35 / 0.15 it read as grey over the imagery).
- **The legend** has the line dashed, a row "aircraft at the loss" with the ring, the floor as an area, and "outside a check" dashed as it is drawn.
- Where a selected instruction was said has its label and no point (the yellow outline begins there); where the autopilot
  took over has no mark (its line begins there; the user, 2026-11-22).
- Still dashed though a track: a silent aircraft's (D144), a ground trace, and any track where terrain or a nearer line hides it.

### AV81 · The live segment is red when it leaves the drawn flown path (the user, 2026-11-22)

`autopilotColour` (`segment.path`): blue on the flown path the view draws, red when any state of the segment is more than 25 m from it, on the
ground or in height (`TRAINING_DEVIATION_EDGES_M[0]`), or when it was flown to another outcome than the sentence's; the same
for every word. Until then red meant "flown on to an outcome other than a landing", so a word stopped at the next word of its
column was always blue. The distance is in place, not in time (`trackSampling.farthestFromLine`: the flown line
from the word on, extended by its last 2 s step, since the live flight has 1 s cycles); it is of the segment only, where the answer's `stored` is of the whole flight from the
first predicted step. The status line says it, in the segment's colour, when it is off the path and always with the wind off: "wind off: 412 m off the stored path".
Measured on the running backend (KRDU, stage A v27, a stage C and a stage D set): wind on ≤ 3.4 m, every segment blue.
**With the wind off a segment starts on the path** (the user, 2026-11-22: "A"): the backend flies the sentence from its first
predicted step to the word in its wind, as the export did (those rows are held to the export's bound and refused past it), and
from the word's cycle on in no wind (`fly.fly_segment`, `SingleExecutor.set_wind`). The state is kept: the ground velocity goes
on and the airspeed steps by the wind. Until then the whole flight was in no wind: a later word's segment started up to 2 km off
the path, and a word the calm flight did not reach was answered with an empty track. Measured (KRDU v27, 6 flights, 18 words):
starts ≤ 0.06 m from the exported path; from the first word 302–2219 m off it at most, from a middle word 11–141 m, from the last
5–47 m; a wind-off segment within 25 m is blue.

### AV82 · The review of 2026-11-22: one definition for what had several (the user: look for bugs, reduce patch-like code)

Bugs. **Fly kept nothing across Evaluate and Learning**: the dock mounted the PilotPanel in Fly and Solve only, so a visit to
another task lost the flight history and the chosen wind (AV78 says they are kept by the page); now it stays mounted, hidden,
from the first visit to Fly on (`WorkbenchLeftDock`). **A wind nobody chose**: while the recorded days loaded or could not be
read, "Recorded" flew the Set wind's 10 m/s from 270°, and a Reset flight vanished when the days came; now there is no wind
setting until they are known (Start and Reset wait, the card says why and has Retry; `wind/useFlyWind.ts`). **A follow that
waits for its flight took the camera later**, with nothing selected or in another task: `followEntity` returns its stop and
`FlightTable` owns it (the clicked flight is followed while it is the selected one and Evaluate is shown). **The bar coloured
how a flight ended by where it flew** ("landing failed" in blue): now the words about the path are coloured.
Structure. The live executor has one request with a typed failure (`trainingAutopilotRequest.ts`; the bar words its kind, no
regex over a message), one hook, and a route per set kind (`trainingAutopilotRoutes.ts`); where a segment is against the drawn
path is one value (`segment.path`). A traffic aircraft's class is one classifier (`trafficClassOf`) for its colour, words,
legend row and count. The procedure limits are built once a set and recoloured (`useProcedureLimits`; 60 polygons a runway were
removed and tessellated again whenever the runway in force changed). The wind drawn is a pure function of the task
(`wind/windSource.ts`), held once, in the store. `TRAINING_DEVIATION_EDGES_M` is in `utils/trainingWordColors.ts`: from
`trainingDeviation.ts` it closed the one import cycle of `src`.
**Fly's live flight is one hook** (`pilot/useLiveFlight.ts`): the flights and whether the newest one's session stands; its
phase, state, poses, wind and history are read from them (a flag for "enabled", one for "flying" and a copy of the last state
had to agree by hand in four places). Hidden, it never flies on.

### AV83 · Evaluate's Details opens fast: the drawn flights listed, 3D first, notes behind ⓘ (the user, 2026-11-23)

A ground-truth evaluation report is 50–180 MB (KAUS 26,287 rows); the window rendered a table row a row and an SVG circle
with a title a dot in two charts — several hundred thousand nodes mounted at once, seconds of a frozen page. Now:
**the per-trajectory list holds only the flights drawn on the map** (`shownFlightKeys`: the drawn layer's flight ids, matched
on a row's `flight_key`; the caption says "the N flights drawn on the map, of M evaluated"); the cards, the aggregates and
the charts stay the whole report's. **A chart's dots are one path a verdict colour** (`DotPath`, a round-capped zero-length
segment a dot), the hovered one read from the pointer's position (`HoverMark`). **The 3D deviation chart is the grid's first**
(it was in the second row, under the fold), and is drawn without its wireframe when the rows share no gate (KRDU: 128 rows
on a 30.48 m runway), its note saying so (`createDeviationScatterRenderer(…, gate | null)`). **No paragraph of explanation**:
each explanation is an ⓘ (`NotesToggle`) beside what it explains — the speed-gate switch, the lateral, the absolute vertical
and the crossing ground speed rows — one short line in plain words, a UI hint, never the thesis's wording (the user: the
first notes read like the paper). The Evaluation card's own ⓘ ("What the measures mean", AV67) is deleted: what it said is
in Details.

**One total, and the card's counts** (the user, 2026-11-23: the card and Details said different totals and
indeterminates; "how many tracks we evaluated is the one total, every other number is noise"). Details opens on the
published three gates, the card's (it opened on a client-side two-gate view: KSMF pass 8,816 / fail 11 against the
card's 8,646 / 181); its first card is the flights evaluated (`report.total`), the only total shown — no count of the
runway arrivals the subset came from, no threshold-crossing rate over all arrival candidates (9,238 / 9,532, another
population; deleted from the Evaluation card too), no solve rate of recorded tracks (1 by construction); pass rate,
failed and indeterminate each once, in their own cards; the speed gate's pass rate over the same total (a flight whose
speed could not be judged is not a pass); the aggregates' caption is "Aggregates". The report's `observed` block (the
crossing rate over all candidates) is no longer read: the reader neither declares nor checks it, and the backend's
observed summary does not send it. A row's `flight_key` is required — the list matches drawn flights by it. A crossing whose
height could not be read (EV24; KSMF 9) reads "no height" in the list, and the charts' note says why it is not drawn. The aggregates table's headers and
labels start with a capital. **The dev server gzips `public/`'s JSON** (`vitePlugins/gzipPublicJson.ts`, tested; level 1; 180 MB →
24 MB): the gzipped bytes are kept by file and ETag (size + mtime) up to 256 MB
of this server's memory — a file's older ETag dropped, a file larger than the bound served but not kept — so only a
file's first request pays the ~3 s of compression; a repeated one is answered 304; a client refusing gzip (`q=0`), a
Range or an unreadable file goes on to Vite with no header set.
