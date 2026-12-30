"""A solve's record: the optimizer's plan beside its replay through the real simulator.

The replay (:func:`rollout_controls`) integrates the optimizer's piecewise-constant commands through
the two-tier executor's plant itself — its C++ ``Plant`` (:class:`ExecutorPlant`; the user, 2026-11-11: one plant,
the replay flies it). The optimizer solves on the same dynamics in casadi (``casadi_lag_dynamics``), and
``tests/test_replay_plant.py`` holds the two to the same track on fixed commands. The replay is the trajectory
``evaluation`` grades. The plan is
the NLP's own dense node states. Both go out as :class:`StateSample` rows of one
:class:`ScenarioOptimization`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from aerodynamic_model.casadi_lag_dynamics import TIME_CONSTANTS_S, Actuators, LagState, start_actuators
from aerodynamic_model.common import GeodeticState
from aerodynamic_model.rollout import RolloutSample, rollout_piecewise_constant
from aircraft.openap_performance import openap_airframe
from optimization.approach_constraints.frame import TargetFrame
from optimization.collocation.components import altitude_floor_m
from executor.airframe_plant import airframe_plant
from judge.arrival import TERMINAL_PLANE_TOLERANCE_M
from judge.record_writer import STATE_DECIMALS
from optimization.optimization_run_config import DEFAULT_ROLLOUT_DT_S, HOLD_TO_THRESHOLD_S

# The replay ground guard sits this far BELOW the NLP's altitude floor. The guard exists
# to truncate DIVERGED replays (tens of metres to kilometres below the floor); but
# min-time plans deliberately RIDE the floor, and a faithful replay oscillates
# centimetres around it (measured: a 3.9 cm dip on a floor-riding HS solve whose
# unguarded replay landed 0.7 m from the target — a zero-margin guard cut that same
# replay 10 km short and failed 97% of an unconstrained batch). 5 m is two orders above
# that noise and far below any real divergence; the terminal evaluation is applied only
# to the final threshold event and is unaffected by where this mid-flight guard sits.
ROLLOUT_GUARD_MARGIN_M = 5.0


def rollout_guard_altitude_m(target_altitude_m: float) -> float:
    """The replay truncation altitude for a solve flying to ``target_altitude_m``:
    the NLP's own floor minus :data:`ROLLOUT_GUARD_MARGIN_M`."""
    return altitude_floor_m(target_altitude_m) - ROLLOUT_GUARD_MARGIN_M


def _quantized_sample(sample: "StateSample") -> dict[str, float]:
    """One ``StateSample`` as a JSON row at the record contract's serialized precision."""
    return {
        key: round(value, STATE_DECIMALS[key]) if key in STATE_DECIMALS else value
        for key, value in asdict(sample).items()
    }


@dataclass
class StateSample:
    t: float
    lat: float
    lon: float
    alt: float
    V: float
    psi: float
    gamma: float
    m: float

    @classmethod
    def from_state(cls, t: float, state: GeodeticState) -> "StateSample":
        return cls(
            t=t,
            lat=state.latitude,
            lon=state.longitude,
            alt=state.altitude,
            V=state.V,
            psi=state.psi,
            gamma=state.gamma,
            m=state.m,
        )


@dataclass
class ScenarioOptimization:
    source: dict[str, Any]
    final_time_s: float
    optimizer_states: list[StateSample]
    simulator_states: list[StateSample]
    # The neutral evaluation-input record (judge.record_writer.evaluation_record) —
    # written to its own *_eval.json by the batch, NOT part of the states file.
    evaluation: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        # Both arrays go out at the record contract's serialized precision (0.56 mm worst
        # case, 30% smaller — see judge.record_writer.STATE_DECIMALS). `simulator_states` is
        # also what the eval record's `states_ref` resolves to, so the two views of the
        # rollout have to be written the same way or they would disagree in the last digits.
        return {
            "source": self.source,
            # The plan's horizon. `t` is deliberately NOT quantized (see judge.record_writer.STATE_DECIMALS);
            # the eval record's `final_time_s` is the replay's last sample, later than this when the replay flew on
            # to the threshold plane (`HOLD_TO_THRESHOLD_S`) or earlier when the guard cut it.
            "final_time_s": self.final_time_s,
            "optimizer_states": [_quantized_sample(s) for s in self.optimizer_states],
            "simulator_states": [_quantized_sample(s) for s in self.simulator_states],
        }

    def shipped_evaluation(self) -> dict[str, Any]:
        """The eval record as a process-pool worker ships it to the parent: states emptied.

        The parent writes the rollout once (the states file) and points the eval record at it via ``states_ref``, so
        pickling the same ~90 KB array a second time inside the eval dict was pure IPC waste. ``final_time_s`` was
        already read off the array."""
        evaluation = dict(self.evaluation)
        evaluation["states"] = []
        return evaluation


def node_states_to_samples(
    node_state: Any, times: list[float], mass: float
) -> list[StateSample]:
    """Reshape the optimizer's node states into timed samples.

    ``times`` aligns 1:1 with ``node_state`` and comes from the optimizer's own
    ``CollocationSolution.dense_times_s`` (prefixed with the caller's t=0 initial state).
    Multiphase solves have per-phase node spacing — free per-phase durations AND
    per-phase auto substep counts — so spreading the nodes evenly over the horizon
    time-warped every constrained plan export.
    """
    samples: list[StateSample] = []
    for values, t in zip(node_state, times, strict=True):
        lat, lon, alt, V, psi, gamma = (float(v) for v in values)
        samples.append(StateSample(t=float(t), lat=lat, lon=lon, alt=alt, V=V,
                                   psi=psi, gamma=gamma, m=mass))
    return samples


class ExecutorPlant:
    """The executor's C++ plant (``simulation/executor/cpp/src/plant.cpp``) behind the shared rollout's interface
    ``step(LagState, Actuators, dt) -> LagState``, with the optimizer's actuator time constants (``TIME_CONSTANTS_S``).

    Its chart is anchored at ``origin`` (the chart's conversions are exact inverses, so the anchor moves no result
    beyond rounding). It integrates in RK4 steps of at most the plant's ``INTEGRATOR_DT_S`` (0.5 s) whatever ``dt``:
    a longer ``dt`` coarsens the samples, not the integration. ψ comes back continuous from the state's own ψ (the plant
    returns it in (−π, π]), as the casadi plant writes it. A step that leaves the real numbers raises ``ValueError``:
    the rollout's envelope exit.
    """

    def __init__(self, airframe: Any, origin: GeodeticState) -> None:
        self._plant = airframe_plant(airframe, origin.latitude, origin.longitude, origin.altitude, TIME_CONSTANTS_S,
                                     thrust_up_time_constant_s=TIME_CONSTANTS_S[0])   # the optimizer's one thrust lag

    def step(self, state: LagState, command: Actuators, dt: float) -> LagState:
        g, a = state.state, state.actuators
        end, actuators = self._plant.step(
            state=[g.latitude, g.longitude, g.altitude, g.V, g.psi, g.gamma, g.m],
            actuators=[a.thrust_fraction, a.bank_rad, a.load_factor],
            command=[command.thrust_fraction, command.bank_rad, command.load_factor], duration_s=dt)
        if not all(math.isfinite(v) for v in actuators):
            raise ValueError("the dynamics left the real numbers")
        lat, lon, alt, speed, psi, gamma, mass = end
        return LagState(GeodeticState(lat, lon, alt, speed, g.psi + math.remainder(psi - g.psi, math.tau), gamma, mass),
                        Actuators(*actuators))


class _GroundCheckedSimulator:
    """``ExecutorPlant`` plus a ground guard (the plant has no envelope check but the real numbers).

    A replay stepping below ``min_altitude_m`` raises, so the shared rollout TRUNCATES
    (its envelope handling) instead of recording subterranean samples — a diverged
    replay used to record kilometres below sea level. Callers pass
    :func:`rollout_guard_altitude_m` (the NLP's floor minus a divergence margin), NOT
    the floor itself: plans ride the floor, and a zero-margin guard truncates faithful
    replays on centimetre-scale integration noise.
    """

    def __init__(self, simulator: ExecutorPlant, min_altitude_m: float) -> None:
        self._simulator = simulator
        self._min_altitude_m = float(min_altitude_m)

    def step(self, state: LagState, control: Actuators, dt: float) -> LagState:
        next_state = self._simulator.step(state, control, dt)
        if next_state.state.altitude < self._min_altitude_m:
            raise ValueError(
                f"altitude {next_state.state.altitude:.1f} m below the trajectory floor "
                f"{self._min_altitude_m:.1f} m"
            )
        return next_state


def rollout_controls(
    initial_state: GeodeticState,
    node_control: Any,
    final_time: float,
    aircraft: Any,
    *,
    dt: float = DEFAULT_ROLLOUT_DT_S,
    segment_durations: Any = None,
    min_altitude_m: float,
    hold_to: GeodeticState | None,
) -> list[RolloutSample]:
    """Roll the piecewise-constant optimizer commands through the plant.

    This produces the "simulator real states": the optimizer's own commands integrated
    through the executor's plant (:class:`ExecutorPlant`, the airframe ``openap`` of ``aircraft``, its chart anchored at
    ``initial_state``), which
    differ from the optimizer's node states (the plan) by the transcription's error.

    Thin adapter over ``aerodynamic_model.rollout_piecewise_constant`` — the actuators start as
    the executor's (``start_actuators``), the shared rollout runs (truncating where the replay
    leaves the envelope; ``require_usable_rollout`` refuses an empty one). Returns one sample per
    rollout sample: its geodetic state, and as its control the ACTUAL actuators at the start of
    the step that produced it (``Actuators``) — what the executor's records carry, so the
    evaluation reads the same load factor at a crossing (``landing_judge.landing_verdict``). ``segment_durations``
    (one per control) drives the multiphase non-uniform schedule; ``None`` = equal segments.
    ``min_altitude_m`` truncates a replay that descends below it — REQUIRED: solve
    replays pass ``rollout_guard_altitude_m(target)``; a target-less replay states
    ``0.0`` (sea level) explicitly. It used to default to 0.0, which never fires for
    an elevated-airport target — a caller that forgot it silently recorded diverged
    replays kilometres below the field as valid rollouts.
    ``hold_to`` (REQUIRED; ``None`` for a target-less replay) is the threshold state the plan ends on: a replay that
    ends more than the evaluation's tolerance short of its plane (across the course ``psi``, through its position) flies
    on with the last command held, to its first sample past the plane, for at most :data:`HOLD_TO_THRESHOLD_S` (none past
    it: the replay as it ended); a replay the guard cut before the plan's end is not flown on.
    """
    commands = [Actuators(*(float(v) for v in row)) for row in node_control]
    sim = _GroundCheckedSimulator(ExecutorPlant(openap_airframe(aircraft), initial_state), min_altitude_m)
    samples = rollout_piecewise_constant(
        sim, LagState(initial_state, start_actuators(commands[0])), commands, final_time,
        integrator_dt=dt,
        segment_durations=list(segment_durations) if segment_durations is not None else None,
        truncate_on_envelope_exit=True,
    )
    if hold_to is not None and samples[-1].t >= final_time - 1e-6:     # a replay the guard cut is not flown on
        samples = samples + _held_to_plane(sim, samples[-1], commands[-1], hold_to, dt)
    return [RolloutSample(s.t, s.state.state, samples[max(i - 1, 0)].state.actuators, s.segment_index)
            for i, s in enumerate(samples)]


def _along_m(frame: TargetFrame, course_psi: float, state: GeodeticState) -> float:
    """``state``'s distance past the threshold plane (m; negative: short of it), along the course ``psi`` (math-ENU)."""
    n, e = frame.to_ne(state.latitude, state.longitude)
    return float(n * math.sin(course_psi) + e * math.cos(course_psi))


def _held_to_plane(sim: Any, last: Any, command: Actuators, threshold: GeodeticState, dt: float) -> list[Any]:
    """The samples after ``last`` (a ``RolloutSample`` of ``LagState``) flown on with ``command`` held, to the first one
    past ``threshold``'s plane; none when ``last`` is within the evaluation's plane tolerance of it or past it (the
    evaluation grades that end as it is), or none crosses in :data:`HOLD_TO_THRESHOLD_S`."""
    frame = TargetFrame(threshold.latitude, threshold.longitude)
    if _along_m(frame, threshold.psi, last.state.state) >= -TERMINAL_PLANE_TOLERANCE_M:
        return []
    on = rollout_piecewise_constant(sim, last.state, [command], HOLD_TO_THRESHOLD_S, integrator_dt=dt,
                                    truncate_on_envelope_exit=True)[1:]
    for i, s in enumerate(on):
        if _along_m(frame, threshold.psi, s.state.state) >= 0.0:
            return [s._replace(t=last.t + s.t, segment_index=last.segment_index) for s in on[: i + 1]]
    return []


def require_usable_rollout(samples: list[RolloutSample]) -> list[RolloutSample]:
    """A rollout truncated before its first full step (envelope exit at t=0) has
    no usable trajectory — fail the scenario loudly instead of exporting a
    degenerate one-sample "solved" record (zero horizontal extent, which nothing
    downstream can arc-length match)."""
    if len(samples) < 2:
        raise ValueError(
            "control rollout exited the flight envelope at its first step — "
            "no usable trajectory"
        )
    return samples
