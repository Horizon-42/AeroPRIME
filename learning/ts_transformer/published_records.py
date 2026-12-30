"""The vocabularies of the published prediction records: the prediction outputs and the horizon modes that a record of
a published experiment carries (``predictionOutput``, ``horizonMode``). The frontend's experiment picker lists the same
values (`apps/frontend/src/data/airportData.ts`, pinned by `tests/test_frontend_mirrors.py`): a published category whose
value it does not list empties every airport's picker.

The executor's records (`campaign.executor_records`, `experiments.executor_replay`) write ``control``; the rolled
position-only baselines (`campaign.baseline_records`) ``position`` / ``rollout``; the optimizer's replays
(`experiments.optimizer_evaluate`) ``optimizer`` / ``to-threshold`` (published since 2026-11-14,
`experiments.rollout_records`); the other values name the experiments of the one-tier model that are still published.
"""

from __future__ import annotations

PREDICTION_STATE = "state"
PREDICTION_CONTROL = "control"
PREDICTION_POSITION = "position"
PREDICTION_OPTIMIZER = "optimizer"
#: Every prediction output a published record may carry: the two above, the retired outputs with published CZML, the
#: baselines' and the optimizer's.
PREDICTION_OUTPUTS_PUBLISHED = (PREDICTION_STATE, PREDICTION_CONTROL, "closure", "plan", "segment-plan",
                                PREDICTION_POSITION, PREDICTION_OPTIMIZER)

HORIZON_NORMALIZED = "normalized"
HORIZON_FULL = "full"
HORIZON_WINDOW = "window"
#: The horizon modes of the one-tier model's published records (the executor's records fly the whole sentence:
#: `experiments.executor_replay.HORIZON`).
HORIZON_MODES = (HORIZON_NORMALIZED, HORIZON_FULL, HORIZON_WINDOW)
#: A rolled baseline's horizon (rolled to the time limit) and an optimizer replay's (flown to the threshold).
HORIZON_ROLLOUT = "rollout"
HORIZON_TO_THRESHOLD = "to-threshold"
