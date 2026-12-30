"""Observed arrivals -> uniform rows: a flight's `FlightSeries` (its rows on the configured grid, its clock and its
position-only fitted-tail supervision), how they are read from the arrival rosters (`load_flight_dicts`) and built
(`build_series`), and the spans read on them. Out of `data/dataset.py` (code review §6.5): the two-tier model reads
these and no window set, so it loads no one-tier module (`outputs`, `training`, `inference`).

Pipeline per flight::

    flight dict  ({id, runway, waypoints: [[t, lon, lat, alt], ...]})
      -> flight_scenarios.build_scenario(..., target_from_threshold=True)   # target, aircraft, mass
      -> flight_scenarios.state_samples_from_track(...)                     # V/psi/gamma per sample
      -> channels.channels_from_states(...)                                 # ENU metres, threshold origin
      -> channels.resample_uniform(...)                                     # regular dt grid (`RowStart`)
      -> measured FlightSeries + position-only fitted-tail supervision

Every one of those steps is an existing, tested seam except the last two. That is on
purpose: the reference records the predictions get judged against are built by the same
functions, so a divergence here would read as model error rather than as a bug.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch

# flight_key is the identity ``id_runway_icao24_landingTime`` — single-sourced in
# flight_scenarios.identity because the optimizer batch derives its record filenames from
# the SAME function; the split key here and both writers' filename stems cannot drift.
from final_approach import bracket_fraction
from flight_scenarios import (
    FittedApproach,
    FlightScenario,
    build_scenario,
    fit_flight_final_approach,
    flight_key,
    state_samples_from_track,
)
from flight_scenarios.datum import flight_to_msl
from trajectory_data_process.harvest.arrivals import load_arrival_flights
from trajectory_data_process.harvest.utc import iso_utc_ms, parse_iso_utc_s

from ts_transformer.data.channels import (
    CHANNELS, POSITION_IDX, channels_from_states, resample_uniform, target_chart_position,
)
from ts_transformer.data.data_provenance import manifest_paths
from aerodynamic_model.coordinate_frames import CoordinateFrame, ENUFrame
from ts_transformer.data.lead_landings import LeadLanding, lead_landings
from ts_transformer.data.series_settings import SeriesSettings
from ts_transformer.geometry.final_approach_geometry import alignment_cosine, runway_axes, threshold_crossing_mask


def dataset_flight_key(source: dict[str, Any], index: int) -> str:
    """Airport-qualified identity used by splits and checkpoint membership."""
    airport = str(source.get("arr_airport") or "").strip().upper()
    key = flight_key(source, index)
    return f"{airport}:{key}" if airport else key


#: Where a built flight's first row lies: seconds after its first kept sample (whose UTC is the arrival record's
#: ``entry_time_utc``), from 0 to less than one step, given its dataset id and its scenario's source. The rows follow it
#: every step (`build_series`).
RowStart = Callable[[str, Mapping[str, Any]], float]


def at_first_sample(dataset_id: str, source: Mapping[str, Any]) -> float:
    """The models' rows: the first at the first kept sample."""
    return 0.0


def on_utc_steps(step_s: float) -> RowStart:
    """Rows on the UTC clock's whole multiples of ``step_s`` (multi-aircraft design §2.1: a step of a scene is one time
    for every aircraft): the first at the first multiple at or after the first kept sample, never before it — nothing is
    extrapolated. The instruction artefact's rows (`experiments.instruction_signals`)."""
    def start(dataset_id: str, source: Mapping[str, Any]) -> float:
        entry = parse_iso_utc_s(source["entry_time_utc"])
        return math.ceil(entry / step_s) * step_s - entry
    return start


@dataclass
class FlightSeries:
    """One observed arrival plus its training-only fitted position supervision."""

    flight_id: str
    scenario: FlightScenario
    frame: CoordinateFrame
    times: np.ndarray        # [N] seconds, uniform dt, 0 at the BUILT flight's first row — its first kept
                             # sample unless `build_series`' row_start placed it later, when the source's
                             # entry_time_utc moved there too
    values: np.ndarray       # [N, C] channel space (see channels.CHANNELS)
    # The observed arrays above remain the only model INPUT and the only arrays exposed to
    # forecast/export.  These arrays extend them with a fitted tail for training TARGETS.
    supervision_times: np.ndarray | None = None    # [M], M >= N
    supervision_values: np.ndarray | None = None   # [M, C]
    supervision_weights: np.ndarray | None = None  # [M, C], fitted velocities are zero
    # Scene context, from the tracks roster: the previous landing on the SAME runway.
    # ``None`` = the roster was never consulted (a series built outside
    # ``load_flight_dicts``); ``LeadLanding(None)`` = consulted, no earlier landing. Read
    # only by the Phase 0 intent channels (intent_conditioning); Phase 1 replaces it
    # with the neighbour set.
    lead_landing: LeadLanding | None = None

    def __post_init__(self) -> None:
        supplied = (
            self.supervision_times is not None,
            self.supervision_values is not None,
            self.supervision_weights is not None,
        )
        if not any(supplied):
            # Backward-compatible measured-only construction for small fixtures and generic
            # consumers that do not need fitted labels.
            self.supervision_times = self.times
            self.supervision_values = self.values
            self.supervision_weights = np.full(
                self.values.shape, 1.0 / self.values.shape[1], dtype=np.float64
            )
        elif not all(supplied):
            raise ValueError("supervision_times/values/weights must be supplied together")
        if not (
            len(self.supervision_times) == len(self.supervision_values)
            == len(self.supervision_weights)
        ):
            raise ValueError("supervision times, values, and weights must align")

    @property
    def n_samples(self) -> int:
        return len(self.times)

    @property
    def n_supervision_samples(self) -> int:
        return len(self.supervision_times)

    @property
    def airport(self) -> str:
        """Arrival airport carried by the canonical manifest record."""
        return str(self.scenario.source.get("arr_airport") or "").strip().upper()

    @property
    def dataset_id(self) -> str:
        """Cross-airport split/checkpoint identity; export stems remain ``flight_id``."""
        return f"{self.airport}:{self.flight_id}" if self.airport else self.flight_id

    @property
    def target_chart(self) -> np.ndarray:
        """The runway target's chart position ``(e, n, u)`` — where "distance to go" is
        measured from. ``(0, 0, 0)`` under the threshold-anchored frames; the frame's
        anchor and the target are different points under ``airport-enu``."""
        return target_chart_position(self.scenario.target, self.frame)


def load_flight_dicts(
    paths: str | Path | Sequence[str | Path],
    *,
    include_flight_keys: set[str] | None = None,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Model-ready flights from authoritative manifests, optionally split-filtered.

    ``include_flight_keys`` uses the airport-qualified checkpoint identity
    ``AIRPORT:flight_key``. The set is reduced to each manifest's local keys before
    :func:`load_arrival_flights` opens source tracks, so an excluded split's trajectory
    values are never read merely to discard them later.
    """
    requested = None if include_flight_keys is None else set(include_flight_keys)
    flights: list[dict[str, Any]] = []
    loaded_keys: set[str] = set()
    for manifest_path in manifest_paths(paths):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        airport = str(manifest.get("airport") or "").strip().upper()
        local_keys = None
        if requested is not None:
            prefix = f"{airport}:"
            local_keys = {
                key[len(prefix):] for key in requested if key.startswith(prefix)
            }
            if not local_keys:
                if verbose:
                    print(f"  {manifest_path}: 0 selected manifest-rostered arrival(s)")
                continue
        manifest_flights = load_arrival_flights(
            manifest_path,
            include_flight_keys=local_keys,
        )
        # Scene context from the same roster the flights came through: the previous
        # same-runway landing, keyed by the manifest's own (airport-local) flight_key.
        keys = [flight_key(flight, index) for index, flight in enumerate(manifest_flights)]
        leads = lead_landings(manifest, manifest_path=manifest_path, flight_keys=keys)
        for key, flight in zip(keys, manifest_flights):
            flight["lead_landing"] = leads[key]
        flights.extend(manifest_flights)
        loaded_keys.update(
            dataset_flight_key(flight, index)
            for index, flight in enumerate(manifest_flights)
        )
        if verbose:
            qualifier = "selected " if requested is not None else ""
            print(
                f"  {manifest_path}: {len(manifest_flights)} "
                f"{qualifier}manifest-rostered arrival(s)"
            )
    if requested is not None:
        missing = requested - loaded_keys
        if missing:
            raise ValueError(
                f"arrival manifests do not roster requested flight {min(missing)!r}"
            )
    return flights


@dataclass
class BuildReport:
    """What survived the build, and why the rest did not.

    Skips are counted and reported rather than silently dropped: a run that quietly trains
    on 20% of the data because most thresholds were missing from the config should be
    obvious from the console, not from a confusing loss curve.
    """

    built: int = 0
    skipped: dict[str, int] = field(default_factory=dict)  # reason -> count
    # The ICAO types of the BUILT series ("unresolved" when the identity has none).
    selected_typecodes: dict[str, int] = field(default_factory=dict)
    # BUILT series without aircraft dynamics, by reason.
    without_dynamics: dict[str, int] = field(default_factory=dict)

    def skip(self, reason: str) -> None:
        self.skipped[reason] = self.skipped.get(reason, 0) + 1

    def select_typecode(self, typecode: str) -> None:
        self.selected_typecodes[typecode] = self.selected_typecodes.get(typecode, 0) + 1

    def keep_without_dynamics(self, reason: str) -> None:
        self.without_dynamics[reason] = self.without_dynamics.get(reason, 0) + 1

    @property
    def total(self) -> int:
        return self.built + sum(self.skipped.values())

    def format(self) -> str:
        lines = [f"built {self.built}/{self.total} series"]
        for reason, count in sorted(self.skipped.items(), key=lambda kv: -kv[1]):
            lines.append(f"  skipped {count:5d}  {reason}")
        if self.selected_typecodes:
            selected = ", ".join(
                f"{code}:{count}"
                for code, count in sorted(
                    self.selected_typecodes.items(), key=lambda item: (-item[1], item[0])
                )
            )
            lines.append(f"  selected aircraft  {selected}")
        if self.without_dynamics:
            lines.append(
                f"  kept {sum(self.without_dynamics.values()):5d}  flights without aircraft "
                "dynamics (trajectory only; see data_selection.json)"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "built": self.built,
            "total": self.total,
            "skipped": dict(sorted(self.skipped.items())),
            "selected_typecodes": dict(sorted(self.selected_typecodes.items())),
            "without_dynamics": dict(sorted(self.without_dynamics.items())),
        }


def _frame_for_scenario(scenario: FlightScenario) -> CoordinateFrame:
    """The flight's chart: ENU at its runway threshold."""
    return ENUFrame.for_state(scenario.target)


def minimum_build_samples(config: SeriesSettings) -> int:
    """The observed grid rows a flight needs to be BUILT: one window of ``seq_len`` rows plus a row after it
    (``seq_len + 1``; a flight cut at its observed threshold crossing may hold one fewer)."""
    return config.seq_len + 1


def build_series(
    flights: Sequence[dict[str, Any]],
    config: SeriesSettings,
    *,
    airport: str | None = None,
    row_start: RowStart = at_first_sample,
) -> tuple[list[FlightSeries], BuildReport]:
    """Flight dicts -> :class:`FlightSeries`, skipping what cannot be built.

    ``row_start`` places each flight's first row (`RowStart`); the rows follow it every ``config.dt_s``. A built flight's
    clock is zero at its first row: when that is after its first kept sample, its scenario source's ``entry_time_utc``
    moves to it (the instants before it are only read to interpolate the first row).

    A flight is skipped when it has no published runway threshold (no ENU frame and no
    target to judge against), when the track is too short to resample onto the grid, or
    when it cannot furnish one window and a row after it (``seq_len + 1`` samples minimum,
    `minimum_build_samples`).

    Every flight is kept by its aircraft: a flight without dynamics as a scenario WITHOUT dynamics (no aircraft,
    unknown mass), counted in ``report.without_dynamics``. No type flies as a stand-in type (the A320 fallback was
    retired on 2026-09-24).
    """
    minimum_samples = minimum_build_samples(config)
    # Stated in seconds of track: at L-1 this is the lookback, the text every stored build
    # report carries.
    too_short = f"track shorter than one window ({(minimum_samples - 1) * config.dt_s:.0f}s)"
    series: list[FlightSeries] = []
    report = BuildReport()

    for index, flight in enumerate(flights):
        # Real inputs come through the harvest arrival manifest and must carry the
        # published CIFP target that made them model-ready. Synthetic fixtures are built
        # from the static threshold configuration and intentionally have no manifest
        # metadata, so they retain that explicit alternate path.
        if flight.get("altitude_source") != "synthetic":
            target_meta = flight.get("runway_target") or {}
            if target_meta.get("threshold_crossing_height_m") is None:
                report.skip("no published runway TCH")
                continue
            if target_meta.get("published_glidepath_deg") is None:
                report.skip("no published runway glidepath")
                continue
        waypoints = flight.get("waypoints") or []
        if len(waypoints) < 2:
            report.skip("track has fewer than 2 waypoints")
            continue

        # Waypoints are [t, lon, lat, alt] and state_samples_from_track keeps every
        # waypoint at time t - t0, so the span is known from the raw dict — check it
        # BEFORE the expensive build (aircraft resolution + per-sample least-squares
        # velocity fits), which too-short flights would otherwise pay for in full.
        span = float(waypoints[-1][0]) - float(waypoints[0][0])
        if span < config.dt_s * (minimum_samples - 1):
            report.skip(too_short)
            continue

        # Into the modeling plane: harvested altitude is ellipsoidal (HAE) while the
        # threshold-anchored channels and the evaluation gates are MSL. Converted HERE, not
        # inside build_scenario alone, because state_samples_from_track below takes the bare
        # waypoint list and so cannot convert itself. Idempotent (see data_pipe/flight_scenarios/datum).
        # Placed after the cheap skips (which read no altitude) so rejected flights don't
        # pay the conversion; ``waypoints`` must be rebound to the converted rows.
        flight = flight_to_msl(flight)
        waypoints = flight["waypoints"]

        scenario = build_scenario(flight, airport=airport, target_from_threshold=True, require_dynamics=False)
        if scenario.target is None:
            runway = flight.get("runway") or "?"
            report.skip(f"no published threshold for runway {runway}")
            continue

        samples = state_samples_from_track(waypoints, mass_kg=scenario.initial.m)
        frame = _frame_for_scenario(scenario)
        target_chart = target_chart_position(scenario.target, frame)
        dataset_id = dataset_flight_key(scenario.source, index)
        start_s = row_start(dataset_id, scenario.source)
        if not 0.0 <= start_s < config.dt_s:
            raise ValueError(f"{dataset_id}: a first row {start_s} s after the first sample is not within one "
                             f"{config.dt_s:g} s step of it")
        # the built flight's clock: zero at its first row
        times, values = channels_from_states(samples, frame)
        times = times - start_s
        grid, resampled = resample_uniform(times, values, config.dt_s)
        # Not redundant with the span pre-check: for a non-dyadic dt the multiply and
        # resample_uniform's floor-divide can round differently at the boundary.
        if len(grid) < minimum_samples:
            report.skip(too_short)
            continue

        fitted = _on_clock(fit_flight_final_approach(flight), start_s)
        if start_s > 0.0:
            # its entry, the arrival record's first kept sample, moves to its first row
            scenario = replace(scenario, source={**scenario.source, "entry_time_utc": iso_utc_ms(
                parse_iso_utc_s(scenario.source["entry_time_utc"]) + start_s)})
        observed_crossing = _observed_threshold_crossing(
            times,
            values,
            frame,
            target_chart=target_chart,
            runway_heading_rad=scenario.target.psi,
            fitted=fitted,
        )
        if observed_crossing is not None:
            crossing_time, _crossing_values = observed_crossing
            before_crossing = grid < crossing_time
            grid = grid[before_crossing]
            resampled = resampled[before_crossing]
            if len(grid) < minimum_samples - 1:
                report.skip(too_short)
                continue

        supervision_times, supervision_values, supervision_weights = _build_supervision(
            samples,
            frame,
            grid,
            resampled,
            config,
            fitted=fitted,
            observed_crossing=observed_crossing,
        )
        resampled = supervision_values[: len(grid)].copy()
        series.append(FlightSeries(
            flight_id=flight_key(scenario.source, index), scenario=scenario, frame=frame,
            times=grid, values=resampled,
            supervision_times=supervision_times,
            supervision_values=supervision_values,
            supervision_weights=supervision_weights,
            lead_landing=flight.get("lead_landing"),
        ))
        report.built += 1
        # Counted on a BUILT series only: the skips above (no threshold, too short) would
        # otherwise be reported as kept.
        report.select_typecode(str(scenario.source["resolved_typecode"] or "unresolved"))
        if not scenario.has_dynamics:
            report.keep_without_dynamics(str(scenario.source["no_dynamics_reason"]))

    return series, report


def _on_clock(fitted: FittedApproach | None, start_s: float) -> FittedApproach | None:
    """``fitted`` (its times from the flight's first kept sample) on the built flight's clock, zero ``start_s`` later."""
    if fitted is None:
        return None
    return replace(fitted, last_observed_time_s=fitted.last_observed_time_s - start_s,
                   crossing_time_s=None if fitted.crossing_time_s is None else fitted.crossing_time_s - start_s)


def _observed_threshold_crossing(
    measured_times: np.ndarray,
    measured_values: np.ndarray,
    frame: CoordinateFrame,
    *,
    target_chart: np.ndarray,
    runway_heading_rad: float,
    fitted: FittedApproach | None,
) -> tuple[float, np.ndarray] | None:
    """Interpolate the measured final's first crossing of the runway threshold plane.

    The plane passes through the TARGET (``target_chart``), normal to the runway course —
    not through the frame origin, which only coincides with the threshold under the
    threshold-anchored frames. With a fit the scan starts after its last sample, on the final;
    without one it starts at row 1 and a crossing counts only ON THE FINAL (contract C3: the row
    past the plane inside the membership cone, the chord flown into it within 30° of the
    course — `final_approach_geometry.threshold_crossing_mask`), or a pass abeam or on an upwind leg
    would cut the flight early (code-health follow-up 14: 3 of the 44 unfitted flights).
    """
    cosine = np.cos(runway_heading_rad)
    sine = np.sin(runway_heading_rad)
    world = np.asarray([
        frame.to_world_horizontal(float(row[0]) - float(target_chart[0]), float(row[1]) - float(target_chart[1]))
        for row in measured_values
    ]).reshape(-1, 2)
    along = world[:, 0] * cosine + world[:, 1] * sine
    first_right_index = fitted.fit.last_sample_index + 1 if fitted is not None else 1
    for right_index in range(first_right_index, len(along)):
        left_index = right_index - 1
        left_along = along[left_index]
        right_along = along[right_index]
        if not (left_along <= 0.0 <= right_along and right_along > left_along):
            continue
        if fitted is None and not _crosses_on_final(world[right_index], world[right_index] - world[left_index],
                                                    runway_heading_rad):
            continue
        # The project's single crossing-fraction definition (final_approach) —
        # the same two-point operation the harvest bracket and the evaluator use.
        fraction = bracket_fraction(float(left_along), float(right_along))
        crossing_time = measured_times[left_index] + fraction * (
            measured_times[right_index] - measured_times[left_index]
        )
        crossing_values = measured_values[left_index] + fraction * (
            measured_values[right_index] - measured_values[left_index]
        )
        return float(crossing_time), crossing_values
    return None


def _crosses_on_final(position: np.ndarray, chord: np.ndarray, runway_heading_rad: float) -> bool:
    """Contract C3 at one row (`final_approach_geometry.threshold_crossing_mask`, the one rule): ``position`` the
    row's world offset from the target, ``chord`` the world step flown into it."""
    f64 = torch.float64
    psi = torch.tensor([runway_heading_rad], dtype=f64)
    point = torch.as_tensor(position, dtype=f64)
    d, xt = runway_axes(point[None, 0:1], point[None, 1:2], psi)
    step = torch.as_tensor(chord, dtype=f64)
    return bool(threshold_crossing_mask(d, xt, alignment_cosine(step[None, 0:1], step[None, 1:2], psi))[0, 0])


def _build_supervision(
    measured_samples,
    frame: CoordinateFrame,
    grid: np.ndarray,
    measured_values: np.ndarray,
    config: SeriesSettings,
    *,
    fitted: FittedApproach | None,
    observed_crossing: tuple[float, np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Observed six-channel labels plus low-weight, position-only fitted tail labels.

    One weight contract, whichever way the track ends. A measured row (the resampled
    samples, and the threshold crossing interpolated between two measured samples) is
    supervised on all six channels at ``1/C``; an extrapolated row (the fitted tail) on the
    position channels only, at ``fitted_tail_position_weight`` spread over them; and the
    TERMINAL row — the crossing, observed or fitted — adds ``fitted_terminal_position_weight``
    spread over the position channels on top of its own. Before 2026-09-09 the observed
    crossing returned at a flat ``1/C`` with no terminal emphasis, so a flight whose ADS-B
    reached the threshold had its terminal position weighted 2.5x less than one whose tail
    had to be fitted (review A-3: 1 of the first 60 KRDU arrivals) — the population every
    FDE is read on, supervised under a contract chosen by coverage.
    """
    channel_count = len(CHANNELS)
    # Row weights sum to one, preserving the previous all-channel mean-MSE scale.
    measured_weights = np.full(
        measured_values.shape, 1.0 / channel_count, dtype=np.float64
    )
    terminal_position_weight = config.fitted_terminal_position_weight / len(POSITION_IDX)
    if observed_crossing is not None:
        crossing_time, crossing_values = observed_crossing
        crossing_weights = np.full((1, channel_count), 1.0 / channel_count, dtype=np.float64)
        crossing_weights[0, list(POSITION_IDX)] += terminal_position_weight
        return (
            np.concatenate([grid, np.asarray([crossing_time])]),
            np.concatenate([measured_values, crossing_values[None, :]], axis=0),
            np.concatenate([measured_weights, crossing_weights], axis=0),
        )
    if (
        config.fitted_tail_position_weight == 0.0
        and config.fitted_terminal_position_weight == 0.0
    ):
        return grid, measured_values, measured_weights

    if fitted is None:
        return grid, measured_values, measured_weights
    tail = fitted.uniform_tail(after_time_s=float(grid[-1]), dt_s=config.dt_s)
    if not tail:
        return grid, measured_values, measured_weights

    # Kinematics are placeholders required by the fixed six-channel tensor shape.  Their
    # supervision weights below are zero, so no extrapolated velocity enters the loss.
    terminal_state = measured_samples[-1][1]
    tail_states = [
        (
            row.time_s,
            type(terminal_state)(
                latitude=row.point.lat,
                longitude=row.point.lon,
                altitude=row.point.alt_m,
                V=terminal_state.V,
                psi=terminal_state.psi,
                gamma=terminal_state.gamma,
                m=terminal_state.m,
            ),
        )
        for row in tail
    ]
    tail_times, tail_values = channels_from_states(tail_states, frame)
    tail_weights = np.zeros_like(tail_values)
    for index in POSITION_IDX:
        tail_weights[:, index] = config.fitted_tail_position_weight / len(POSITION_IDX)
        tail_weights[-1, index] += terminal_position_weight

    return (
        np.concatenate([grid, tail_times]),
        np.concatenate([measured_values, tail_values], axis=0),
        np.concatenate([measured_weights, tail_weights], axis=0),
    )
