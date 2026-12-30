"""The write side of the evaluation record contract: the records every producer writes and :mod:`judge.records` reads.

One trajectory, one record: ``source`` (with its ``subject``), ``initial_state``, ``target_state``, ``final_time_s``, the
timed ``states`` and their 1:1 ZOH-aligned ``controls`` — a solved record (:func:`evaluation_record`), an observed
reference (:func:`reference_evaluation_record`: no controls, the states inline or in a shared track file through
``states_ref``) or an unsolved one (:func:`failed_evaluation_record`: empty lists). Producers: the optimizer batch
(``optimization``), the learned model's export (``ts_transformer/inference/export.py``), the Solve view's
optimizer job; the harvest's observed records write their states with :func:`state_dict`. Its own imports are the stdlib
and :mod:`judge.records` (a state is read by its attributes, no modeling class is imported), so a torch or casadi
environment imports it as it is.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Sequence

from judge.records import STATE_KEYS, SUBJECTS

if TYPE_CHECKING:
    from aerodynamic_model.common import GeodeticState
    from aerodynamic_model.rollout import RolloutSample

#: The key of a shared observed-track file's state array (a reference record's ``states_ref.key``).
OBSERVED_TRACK_KEY = "states"


# ── Serialized precision ──────────────────────────────────────────────────────
#
# Records are JSON, so every number costs its decimal text. Written at full float repr a
# single state row is 185 bytes — `"lat":35.766821578167715` carries 17 significant digits
# for a quantity whose SOURCE resolution (ADS-B position) is metres and whose gates are
# metre-scale. Rounding to the precision below makes the timed arrays 30% smaller with a
# worst-case position shift of 0.56 mm (measured over a KRDU batch), four orders below the
# tightest thing anything downstream compares (`judge.arrival`'s 1 cm target check).
#
# It applies ONLY to the timed state/control ARRAYS. `initial_state` and `target_state` are
# left at full precision deliberately: those ARE what the 1 cm check measures, and a 1 cm
# budget is not somewhere to spend half a rounding step.
#
# `t` is deliberately NOT in the table. It is the one field carrying hard contracts —
# `final_time_s == states[-1]["t"]` to 1e-6, and strictly increasing offsets — and
# `ts_transformer` exports normalized clocks whose relative offsets are tiny by
# construction (a regression test pins a 3.7e-13 s horizon surviving export). Quantizing
# time would collapse those to ties for a further 7 percentage points of file size; not
# worth putting an ordering invariant on a budget.
STATE_DECIMALS = {
    "lat": 8,      # 1.1 mm
    "lon": 8,      # 1.1 mm
    "alt": 3,      # 1 mm
    "V": 4,        # 0.1 mm/s
    "psi": 9,      # 2e-9 rad = 0.05 mm over the 25 km ring
    "gamma": 9,
    "m": 3,        # 1 g
}
CONTROL_DECIMALS = {"thrust_fraction": 9, "bank_rad": 9, "load_factor": 9}


def _quantize(row: dict[str, float], decimals: dict[str, int]) -> dict[str, float]:
    """One row at the serialized precision above; unknown keys pass through untouched."""
    return {
        key: (round(value, decimals[key]) if key in decimals else value)
        for key, value in row.items()
    }


def timed_state_row(t: float, state: GeodeticState) -> dict[str, float]:
    """One timed state row of a record's ``states`` array, at serialized precision."""
    return _quantize({"t": float(t), **state_dict(state)}, STATE_DECIMALS)


def control_row(control: Any) -> dict[str, float]:
    """One row of a record's ``controls`` array, at serialized precision."""
    return _quantize(
        {key: float(value) for key, value in asdict(control).items()}, CONTROL_DECIMALS
    )


#: The ``GeodeticState`` field of each key of the evaluation contract (`judge.records.STATE_KEYS`, in its order).
_STATE_FIELDS = dict(zip(STATE_KEYS, ("latitude", "longitude", "altitude", "V", "psi", "gamma", "m"), strict=True))


def state_dict(state: GeodeticState) -> dict[str, float]:
    """A ``GeodeticState`` in the evaluation contract's key naming (`STATE_KEYS`)."""
    return {key: getattr(state, field) for key, field in _STATE_FIELDS.items()}


def evaluation_record(
    initial: GeodeticState,
    target: GeodeticState,
    samples: Sequence[RolloutSample],
    source: dict[str, Any],
    *,
    subject: str,
) -> dict[str, Any]:
    """The solved-trajectory record: rollout states + their 1:1 aligned controls."""
    states = [timed_state_row(s.t, s.state) for s in samples]
    return {
        "source": {**source, "subject": _subject(subject)},
        "initial_state": state_dict(initial),
        "target_state": state_dict(target),
        # Read back OFF the serialized array, never recomputed from the sample: the record
        # contract requires `final_time_s == states[-1]["t"]` to 1e-6, and the array is
        # quantized (see STATE_DECIMALS). Deriving it here is what makes that structural.
        "final_time_s": states[-1]["t"],
        "states": states,
        "controls": [control_row(s.control) for s in samples],
    }


def reference_evaluation_record(
    initial: GeodeticState,
    target: GeodeticState,
    timed_states: Sequence[tuple[float, GeodeticState]],
    source: dict[str, Any],
    *,
    subject: str,
    track_ref: str | None = None,
) -> dict[str, Any]:
    """An OBSERVED track as an evaluation record (the comparison reference).

    ``timed_states`` is the track with derived kinematics (t rebased to 0 —
    ``flight_scenarios.state_samples_from_track``). Observed data carries no
    control inputs, so ``controls`` is EMPTY — the contract's marker for a
    reference record (vs the aligned 1:1 list of a solver record).

    ``track_ref`` (a path relative to the record) puts the state array in a shared file
    instead of inline; the record then carries ``states_ref``, exactly as a solved record
    does for its ``*_states.json``. Same states either way (the optimizer batch's shared store:
    ``record_files.OBSERVED_TRACKS_DIR``).
    """
    states = observed_track_states(timed_states)
    record = {
        "source": {**source, "subject": _subject(subject)},
        "initial_state": state_dict(initial),
        "target_state": state_dict(target),
        # Off the serialized array, for the same reason as `evaluation_record` above — and
        # here it must match the SHARED track file the record points at, not this list.
        "final_time_s": states[-1]["t"],
        "states": [],
        "controls": [],
    }
    if track_ref is None:
        record["states"] = states
    else:
        record["states_ref"] = {"file": track_ref, "key": OBSERVED_TRACK_KEY}
    return record


def observed_track_states(
    timed_states: Sequence[tuple[float, GeodeticState]],
) -> list[dict[str, Any]]:
    """The timed observed states in the record contract's state shape."""
    return [timed_state_row(t, s) for t, s in timed_states]


def observed_track_document(
    timed_states: Sequence[tuple[float, GeodeticState]],
) -> dict[str, Any]:
    """The shared observed-track file a reference record's ``states_ref`` points into."""
    return {OBSERVED_TRACK_KEY: observed_track_states(timed_states)}


def failed_evaluation_record(
    initial: GeodeticState,
    target: GeodeticState | None,
    source: dict[str, Any],
    reason: str,
    *,
    subject: str,
) -> dict[str, Any]:
    """The unsolved-configuration record: boundary conditions kept, empty lists.

    Empty ``states``/``controls`` are the contract's marker for "no solution" —
    the evaluation batch computes the solve rate from these.
    """
    return {
        "source": {**source, "subject": _subject(subject)},
        "initial_state": state_dict(initial),
        "target_state": state_dict(target) if target is not None else None,
        "final_time_s": None,
        "states": [],
        "controls": [],
        "reason": reason,
    }


def _subject(value: str) -> str:
    if value not in SUBJECTS:
        raise ValueError(f"invalid evaluation subject {value!r}")
    return value
