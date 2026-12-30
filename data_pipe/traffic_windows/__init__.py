"""The traffic windows: the one layer that builds the multi-aircraft windows every method flies (the two-tier model,
the optimizer, the baselines), from the data alone, before any executor or vocabulary acts.

The layer stands above the labeller (it reads the instruction artefact's signals, and the labeller's track refusals
and runway readings as data) and below every method. Its rules: the architecture plan, step 4
(`docs/architecture_lanes_plan.md`, the user's requirements of 2026-11-13).

- `commandable` — rule 1: which flights may be commanded.
- `recorded` — a flight as a scene replays it (its 2 s rows, its runway in force R and go-around flag G by row, read from
  the labelled artefact), and the aircraft of a window at one step.
- `scene` — every flight of one airport and one split, a window (its commanded aircraft and its scene) and the scenes of
  the augmented kinds.
- `kind_names` — the kinds' names and the kind a window is recorded as (`kind_of`): a leaf with no import, which the
  window record and the optimizer read.
- `kinds` — the augmented windows: A (a flight inserted), D (the aircraft ahead moved), B (the commanded start moved) and
  the compressed window; their ranges, the draw of a window of a kind, and window B judged on its moved start.
- `multi` — the windows of several commanded aircraft: the anchors, who joins, who is taken over, the left-out rule.
- `record` — a window as a record (`WindowRecord`), the one format every method reads a window from.
- `fixed_sets` — the fixed window sets: the real and augmented lists of one split, drawn once and rebuilt from their
  records; the test set keeps a window only when every method can fly every commanded aircraft of it.
- `motion` — the motion of rows (the separation judge's and the prior's input) and a moved start (`Move`).
- `judge`, `established`, `runways` — the inputs of the shared separation judge (`traffic_scene.separation`) for the
  aircraft of a window at one step.

The modules from `recorded` on were `ts_transformer.post.{recorded,scene,window_kinds,traffic,established,runways}`,
`ts_transformer.multi.windows` and `ts_transformer.prior.inputs.motion` until step 4.2 moved them here unchanged. Step
4.4 moved the kinds' ranges and draw (from the two-tier campaign), the moved start (`ts_transformer.autopilot.start`)
and the window record (`scenes.windows`) here, and the fixed window sets (`ts_transformer.campaign.fixed_windows`).
"""
