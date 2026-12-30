"""The frontend's mirrors of this package's vocabularies, pinned.

`apps/frontend/src/data/airportData.ts` restates two of this package's vocabularies in
TypeScript — `EXPERIMENT_PREDICTION_OUTPUTS` for `published_records.PREDICTION_OUTPUTS_PUBLISHED` and
`EXPERIMENT_HORIZON_MODES` for `published_records.HORIZON_MODES` followed by the executor replay's own
horizon (its records fly the whole sentence; published under Experiments since 2026-09-24), then the rolled baselines'
and the optimizer's (published since 2026-11-14). It cannot import them, the publisher
writes each run's values straight through, and the picker's manifest validator rejects a
category whose value is not listed — and, through `.every`, the whole airport's manifest
with it. Twice a new output was published before the mirror learned it (`closure`
2026-09-07, `plan` 2026-09-12); each time every airport's picker went empty. These tests
fail the day a mirror differs from its source. The comparison is ORDER-SENSITIVE on
purpose: the mirror is meant to read like the source, and a reorder is a one-line edit.
"""

from __future__ import annotations

import re

import pytest

from ts_transformer.experiments.executor_replay import HORIZON as EXECUTOR_HORIZON
from ts_transformer.published_records import (
    HORIZON_MODES, HORIZON_ROLLOUT, HORIZON_TO_THRESHOLD, PREDICTION_OUTPUTS_PUBLISHED,
)
from ts_transformer.repo_layout import REPO_ROOT

AIRPORT_DATA_TS = REPO_ROOT / "apps" / "frontend" / "src" / "data" / "airportData.ts"

_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)


def frontend_vocabulary(name: str) -> tuple[str, ...]:
    """The string literals of `export const <name> = [...] as const` in the frontend file."""
    source = AIRPORT_DATA_TS.read_text(encoding="utf-8")
    match = re.search(rf"export const {name} = \[(?P<body>.*?)\]\s*as\s+const", source, re.DOTALL)
    assert match is not None, f"{name} not found in {AIRPORT_DATA_TS}"
    return tuple(re.findall(r'"([^"]+)"', _COMMENT.sub("", match.group("body"))))


@pytest.mark.parametrize(
    ("frontend_name", "vocabulary"),
    [
        ("EXPERIMENT_PREDICTION_OUTPUTS", PREDICTION_OUTPUTS_PUBLISHED),
        ("EXPERIMENT_HORIZON_MODES", (*HORIZON_MODES, EXECUTOR_HORIZON, HORIZON_ROLLOUT, HORIZON_TO_THRESHOLD)),
    ],
)
def test_frontend_vocabulary_mirrors_the_published_records(frontend_name, vocabulary):
    assert frontend_vocabulary(frontend_name) == tuple(vocabulary)


TRAINING_SETTINGS_TS = REPO_ROOT / "apps" / "frontend" / "src" / "data" / "trainingSettings.ts"


def test_the_learning_views_compared_rows_read_what_the_export_writes():
    """`trainingSettings.ts`'s `SETTING_GROUPS` reads each row at a path of a block the export writes: a base model's
    (`prior.checkpoint.trained_settings`: ``model`` = `PriorConfig`, ``training`` = `TrainConfig`, ``parameters``) and a
    campaign's (`window_training_export.campaign_training`: ``settings`` = stage C's `Settings` or stage D's
    `MultiSettings`, ``loss``). A path that is none of them is a row that is never filled."""
    from dataclasses import fields

    from ts_transformer.campaign.multi_settings import MultiSettings
    from ts_transformer.campaign.round_settings import Settings
    from ts_transformer.prior.model import PriorConfig
    from ts_transformer.prior.train import TrainConfig

    names = lambda *classes: {field.name for cls in classes for field in fields(cls)}
    known = {("model",): names(PriorConfig), ("training",): names(TrainConfig), (): {"parameters"},
             ("settings",): names(Settings, MultiSettings), ("loss",): {"clip", "kl_weight"}}
    source = _COMMENT.sub("", TRAINING_SETTINGS_TS.read_text(encoding="utf-8"))
    paths = [tuple(re.findall(r'"([a-z_]+)"', path)) for path in re.findall(r"(?:base|campaign): \[([^\]]*)\]", source)]
    assert len(paths) >= 40
    assert [path for path in paths if path[-1] not in known[path[:-1]]] == []


def test_the_training_views_traffic_kinds_are_the_exports():
    """`trainingWindowSample.ts`'s `TRAINING_WINDOW_TRAFFIC_KINDS` (the reader refuses any other kind) mirrors
    `window_training_export.DRAWN_KINDS`, the kinds the export writes."""
    from ts_transformer.campaign.window_training_export import DRAWN_KINDS

    source = (REPO_ROOT / "apps" / "frontend" / "src" / "data" / "trainingWindowSample.ts").read_text(encoding="utf-8")
    match = re.search(r"export const TRAINING_WINDOW_TRAFFIC_KINDS = \[(?P<body>.*?)\]\s*as\s+const", source, re.DOTALL)
    assert match is not None and tuple(re.findall(r'"([^"]+)"', match.group("body"))) == DRAWN_KINDS
