"""Position-only trajectory baselines: PatchTST, iTransformer and MAIFormer on one data and training contract.

The baselines predict where every arrival in a scene is ``future_rows`` steps after an anchor time, from its own
positions over the ``history_rows`` steps up to the anchor. Their only input is position: east, north and height in the
airport frame. They read no velocity. The velocities the instruction artefact stores come from a least-squares fit over
a window centred on each row, so the velocity at the anchor already reads positions after it. Reading position only
keeps that future information out of the input.

Modules, from data to model:

- `config` — `BaselineConfig`, every setting of a run, written into its checkpoint.
- `tracks` — the flights of one artefact split as position rows on the UTC step grid (torch-free).
- `scenes` — the anchor times and the aircraft in each scene (torch-free).
- `frame` — the relative frame: the models' inputs and outputs from positions in metres.
- `batches` — scenes as padded tensors with an agent mask.
- `models` — the two vendored single-aircraft models behind one scene interface; `maiformer` — the multi-agent model.
- `training` — the fit loop, checkpoint selection by the select loss, the checkpoint file.
- `rollout` — a model rolled from a flight's start, 8 rows a step, the recorded traffic around it (MAIFormer).

A baseline is evaluated as the two-tier model is: rolled to the runway threshold and judged by the executor's events and
the evaluation package (`data_pipe/track_judge.py`, `campaign/baseline_records.py`, `experiments/baseline_evaluate.py`); this package has no
evaluation of its own.

The data are the two-tier line's own (`data_pipe/labeller/artefact.py` signals): the same flights, the same day split and the
same UTC rows. Training reads the train and select splits only. The val split is read once by `baseline_evaluate`.
Test days are never in an artefact.

Contracts: ts_transformer `CLAUDE.md` (C32).
"""
