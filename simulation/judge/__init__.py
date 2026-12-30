"""Standards-informed runway-threshold trajectory evaluation: the judging core (records, the arrival, thresholds,
speed gate, wind, metrics, the reference comparison). Part of the shared simulation environment (architecture step 2,
2026-11-11; moved from `apps/evaluation/`, which keeps the reports): it imports nothing outside `simulation/`. The
landing judge of a flown sentence is `landing_judge` (beside this package, architecture review 2.4)."""

from judge.arrival import ArrivalDeviation, ArrivalOutcome, arrival_deviation
from judge.context import resolve_context
from judge.metrics import TrajectoryEvaluation, evaluate_batch, evaluate_batch_and_subset, evaluate_record
from judge.records import TrajectoryRecord, iter_records, load_record, load_records, record_from_dict
from judge.reference import (
    compare_to_reference,
    horizontal_arc_length_m,
    load_reference,
    reference_span,
    resample_by_arc_length,
)
from judge.speed_gate import SpeedGateBounds, speed_gate_bounds
from judge.stats import percentile
from judge.thresholds import AssessmentContext, ResolvedLimits

__all__ = [
    "AssessmentContext",
    "ArrivalDeviation",
    "ArrivalOutcome",
    "ResolvedLimits",
    "SpeedGateBounds",
    "TrajectoryEvaluation",
    "TrajectoryRecord",
    "arrival_deviation",
    "compare_to_reference",
    "evaluate_batch",
    "evaluate_batch_and_subset",
    "evaluate_record",
    "horizontal_arc_length_m",
    "iter_records",
    "load_record",
    "load_records",
    "load_reference",
    "percentile",
    "record_from_dict",
    "reference_span",
    "resample_by_arc_length",
    "resolve_context",
    "speed_gate_bounds",
]
