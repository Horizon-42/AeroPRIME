"""The comparison CZML's sources (architecture review 4.9, 2026-11-20): what each kind of record draws in a group.

A solved record's ``*_states.json`` is one of two sources, told apart by its state keys (`states_schema`):

- **optimizer** (``optimizer_states``, ``simulator_states``): the optimizer's plan (orange) and its forward rollout
  (blue, yellow when the evaluation failed it: "off target"), on the record's own clock;
- **predicted** (``predicted_states``, ``observed_states``): the faded lookback the model was conditioned on, then
  the forecast (purple), moved from the record's anchor clock onto the arrival window's (`prediction_tracks`).

Each source gives its paths in drawing order, the states a group's ``initialState`` is read from, and — a
prediction only — its anchor on the arrival window's clock (the losses of separation are written on it). The
builder (`build_scenario_comparison_czml.build_runway_comparison`) does the rest the same for both.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

# RGBA colours (0-255) for the three trajectories. These must stay in sync with the frontend
# legend / path colours in apps/frontend/src/utils/trajectoryRenderModel.ts (COMPARISON_KIND_COLORS):
#   optimizer → "Optimize states" (orange),  simulator → "Optimize results" (blue).
REFERENCE_COLOR = (235, 235, 235, 200)   # observed ADS-B (white)
OPTIMIZER_COLOR = (255, 140, 0, 220)     # optimizer plan — "Optimize states" (orange)
SIMULATOR_COLOR = (40, 120, 255, 220)    # simulator rollout — "Optimize results" (blue)
# Solved but FAILED the evaluation gates ("off target"): the OPTIMIZATION RESULT (simulator)
# path renders bright yellow — it is the trajectory that missed (or truncated at the ground
# guard mid-flight), so the marking is on IT.
OFF_TARGET_COLOR = (255, 205, 40, 235)       # the simulator/result path
PREDICTION_COLOR = (170, 90, 230, 225)       # learned prediction — "Predicted" (purple)
# The OBSERVED track leading into the forecast: same hue as the prediction but faded, so the
# pair reads as one continuous track going from "given" to "predicted". Without it the purple
# line starts in mid-air at the anchor with nothing joining it to the beginning of the approach.
# It is the track BEFORE the anchor, which is the model's input window only when the anchor is
# L−1 (`seq_len − 1`) — the case every batch except a re-anchored anytime record. See
# `_lookback_states`.
LOOKBACK_COLOR = (170, 90, 230, 85)          # observed-before-anchor — "Lookback" (faded purple)

# The two states-file schemas of a solved record, each mapping to the entity
# prefixes the frontend derives `kind` from (kindOfEntityId in useComparisonTrajectoryLayer).
#
#   optimizer (optimization)     opt- the NLP's plan, sim- the true-dynamics replay
#   predicted (learning/ts_transformer)   pred- the learned forecast, look- its input window
#
# A learned predictor has no plan/replay split — it emits one trajectory and no controls —
# so it gets its own kind rather than borrowing `optimizer`, which would make the legend
# ("Optimize states") lie about what is drawn.
#
# `observed_states` is part of the prediction schema, not an optional extra: it is the whole
# observed track (negative t before the anchor) and it is the ONLY source for the lookback the
# model was conditioned on. Requiring it here fails loudly on a record that cannot be drawn
# completely, instead of silently emitting a forecast that begins in mid-air.
_OPTIMIZER_SCHEMA = ("optimizer_states", "simulator_states")
_PREDICTION_SCHEMA = ("predicted_states", "observed_states")
OPTIMIZER, PREDICTED = "optimizer", "predicted"


def states_schema(state_data: dict[str, Any]) -> str:
    """``"optimizer"`` or ``"predicted"``, from which state keys a states file carries."""
    if all(key in state_data for key in _OPTIMIZER_SCHEMA):
        return OPTIMIZER
    if all(key in state_data for key in _PREDICTION_SCHEMA):
        return PREDICTED
    raise KeyError(
        f"states file has neither the optimizer schema {_OPTIMIZER_SCHEMA} nor the "
        f"prediction schema {_PREDICTION_SCHEMA}; got keys {sorted(state_data)}"
    )


@dataclass(frozen=True)
class SourcePath:
    """One path entity of a group: its id ``<prefix>-<group>``, its label, its ``kind`` property, states, colour."""

    prefix: str
    name: str
    kind: str
    states: list[dict[str, Any]]
    color: tuple[int, int, int, int]


@dataclass(frozen=True)
class SourceTracks:
    """What one record draws: its paths in order, the states its ``initialState`` is read from, and a prediction's
    anchor on the arrival window's clock (None for the optimizer)."""

    paths: tuple[SourcePath, ...]
    initial_states: list[dict[str, Any]]
    anchor_time_s: float | None


def _time_shifted(states: list[dict[str, Any]], offset_s: float) -> list[dict[str, Any]]:
    """The same states with every ``t`` moved by ``offset_s`` seconds."""
    return [{**state, "t": state["t"] + offset_s} for state in states]


def _lookback_states(observed_states: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The observed track before the forecast: everything up to and including the anchor.

    A prediction record rebases time so ``t = 0`` IS the anchor, which makes this the
    negative-``t`` half of ``observed_states``. The anchor sample itself (``t == 0``) belongs to
    both halves — it is literally the same state object in the record — so keeping it here joins
    the faded segment to the prediction with no gap.

    **It is the model's input window only at the L−1 anchor.** There the two coincide exactly
    (the record's series starts at the arrival window and the anchor is ``seq_len − 1``), which
    is why every batch but one can read this line as "what the model was shown". A re-anchored
    anytime record (`learning/run_ts.py anytime_curve --write-records`) anchors hundreds of seconds
    later, so this segment is the whole approach flown so far while the model saw only its last
    ``seq_len`` samples. The record carries no ``seq_len``, so narrowing it here is not possible
    without a record-contract field — see `notes/code-health-followups.md`.
    """
    return [state for state in observed_states if state["t"] <= 0.0]


def optimizer_tracks(state_data: dict[str, Any], flight_id: str | None, off_target: bool) -> SourceTracks:
    """The optimizer's plan and its rollout; the rollout in the off-target colour, labelled so, when ``off_target``.
    Terminal-verdict colouring is the optimizer's only: a prediction keeps its kind colour, so that prediction error
    and the operational terminal assessment stay distinct (the group's ``status`` says it either way)."""
    optimizer_states = state_data["optimizer_states"]
    simulator_states = state_data["simulator_states"]
    return SourceTracks(
        paths=(SourcePath("opt", f"Opt {flight_id}", "optimizer", optimizer_states, OPTIMIZER_COLOR),
               SourcePath("sim", f"Sim {flight_id} (off target)" if off_target else f"Sim {flight_id}", "simulator",
                          simulator_states, OFF_TARGET_COLOR if off_target else SIMULATOR_COLOR)),
        initial_states=optimizer_states or simulator_states,
        anchor_time_s=None)


def prediction_tracks(state_data: dict[str, Any], flight_id: str | None, off_target: bool) -> SourceTracks:
    """The lookback and the forecast, moved onto the arrival window's clock (``off_target`` changes nothing here).

    A prediction record rebases its own time so t=0 is the ANCHOR — the last observed sample the model was shown,
    typically `seq_len` samples into the approach. Every other entity in the group is on the ARRIVAL window's origin
    (t=0 = terminal-ring entry), so writing the prediction's times through unshifted drew it `anchorTimeS` seconds
    EARLY: measured on KRDU 05L, the forecast's first sample (bit-identical to the reference's t=118 s sample) was
    plotted at t=0, 12.0 km from where the reference then was. Shifting both the forecast and its lookback back onto
    the observed timeline puts every entity of a group on one clock again.

    Two entities for one continuous track (rather than one concatenated path): the input segment carries its own,
    lower-alpha colour, so a viewer sees where "given" ends and "predicted" begins. One forecast path, not two: a
    learned predictor has no plan-vs-replay split."""
    anchor_time_s = float(state_data["source"]["anchorTimeS"])
    predicted_states = _time_shifted(state_data["predicted_states"], anchor_time_s)
    lookback_states = _time_shifted(_lookback_states(state_data["observed_states"]), anchor_time_s)
    return SourceTracks(
        paths=(SourcePath("look", f"Lookback {flight_id}", "lookback", lookback_states, LOOKBACK_COLOR),
               SourcePath("pred", f"Pred {flight_id}", "predicted", predicted_states, PREDICTION_COLOR)),
        initial_states=predicted_states,
        anchor_time_s=anchor_time_s)


#: Each source's adapter, by `states_schema`.
SOURCES: dict[str, Callable[[dict[str, Any], str | None, bool], SourceTracks]] = {
    OPTIMIZER: optimizer_tracks, PREDICTED: prediction_tracks}
