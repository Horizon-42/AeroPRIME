"""Find a record's assessment context among the contexts of its airport's runway ends.

The contexts are built from the harvest's airport data by `trajectory_data_process.harvest.assessment_context`.
"""

from __future__ import annotations

from collections.abc import Mapping

from judge.records import TrajectoryRecord
from judge.thresholds import AssessmentContext

ContextKey = tuple[str, str]


def resolve_context(
    record: TrajectoryRecord,
    contexts: Mapping[ContextKey, AssessmentContext],
) -> AssessmentContext:
    key = (record.airport, record.runway)
    try:
        return contexts[key]
    except KeyError as exc:
        raise ValueError(f"no assessment context for {key[0]} runway {key[1]}") from exc
