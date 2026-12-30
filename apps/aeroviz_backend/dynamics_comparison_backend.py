"""dynamics_comparison_backend.py
================================
Backend for Fly's *Dynamics Comparison*.

Flies one start under one constant command five ways on the lag plant (``compare_lag_dynamics`` in
``optimization/dynamics_comparison.py``: every point mass behind the same three actuators, on the type's
``openap`` airframe at its landing mass, as the live flight and the Solve optimizer fly) and turns the result into:

  * a multi-system CZML the frontend loads into a ``CzmlDataSource`` and plays on Cesium's own clock — one colored,
    growing path per system, each a separate entity so the frontend can hide any one of them, and
  * a ``chart`` payload: per-sample horizontal / altitude / heading / speed / path-angle error of A, C, D, F against
    the reference B, plus the final values.

The command is held for the whole run, inside the boxes and the thrust ceiling at the start (`simulation_backend`);
the roll-rate window is not applied (it is a law of a command that moves; a held command's bank is reached at the
actuator's own rate).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
from typing import Any

from aeroviz_backend import paths  # noqa: F401
from aeroviz_backend.http_errors import NotFound
from aeroviz_backend.casadi_lock import CASADI_LOCK
from aeroviz_backend.czml_common import EPOCH, document_packet, iso
from aeroviz_backend.dynamics_comparison_history import (
    CHART_KEYS,
    ERROR_FIELDS,
    average_history,
    clear_history,
    history_count,
    save_record,
)
from aeroviz_backend.fly_aircraft import fly_aircraft
from aeroviz_backend.simulation_backend import (
    format_actuators,
    format_geodetic_state,
    lift_and_drag,
    read_command,
    read_geodetic_state,
    read_number,
    read_required_mapping,
    read_string,
    thrust_ceiling,
)
from aerodynamic_model.casadi_lag_dynamics import Actuators, start_actuators
from aerodynamic_model.common import GeodeticState

from optimization.dynamics_comparison import (
    REFERENCE_KEY,
    compare_lag_dynamics,
    error_series,
    even_sample_indices,
)


_ENTITY_PREFIX = "dyncmp-"
_AIRCRAFT_MODEL_URI = "/models/aircraft.glb"

MIN_DURATION_S = 5.0
MAX_DURATION_S = 600.0
MIN_DT_S = 0.05
MAX_DT_S = 1.0
MAX_SAMPLES = 220
# Target playback wall-time at the doc multiplier, so a long flight does not take
# minutes to watch.
_TARGET_PLAYBACK_S = 40.0

# Per-system presentation: colour (rgba), label and whether it is the reference.
# Colours are distinct and read intuitively — A (worst drift) warm, B (truth)
# near-white, C/D cool — and B/C deliberately differ so the user can tell them
# apart even though C overlaps B physically.
_SYSTEMS = (
    {
        "key": "A",
        "label": "A · fixed tangent ENU (drifts)",
        "color": (244, 114, 22, 240),
        "reference": False,
    },
    {
        "key": "B",
        "label": "B · re-anchored ENU (reference)",
        "color": (226, 232, 240, 245),
        "reference": True,
    },
    {
        "key": "C",
        "label": "C · geodetic RHS, +transport (approx)",
        "color": (56, 189, 248, 240),
        "reference": False,
    },
    {
        "key": "D",
        "label": "D · geodetic RHS, no transport",
        "color": (250, 204, 21, 240),
        "reference": False,
    },
    {
        # The geodetic RHS with the EXACT (FULL) transport — adds the psi cross
        # term C's "approx" transport drops.  It sits even closer to truth B than
        # C, so this is the formal APPROX-vs-FULL transport comparison.  Magenta
        # so it reads distinctly against cyan C, which it overlaps physically.
        "key": "F",
        "label": "F · geodetic RHS, full transport (the optimizer's plant)",
        "color": (236, 72, 153, 240),
        "reference": False,
    },
)


def _systems_payload() -> list[dict[str, Any]]:
    return [
        {
            "key": system["key"],
            "label": system["label"],
            "colorRgba": list(system["color"]),
            "isReference": system["reference"],
        }
        for system in _SYSTEMS
    ]


class DynamicsComparisonBackend:
    def run(self, payload: dict[str, Any]) -> dict[str, Any]:
        # the steppers are casadi graphs (not thread-safe); serialise with the shared casadi lock (see casadi_lock). By
        # default this runs in an isolated worker, where the lock is the worker's own, uncontended.
        with CASADI_LOCK:
            return self._run(payload)

    def _run(self, payload: dict[str, Any]) -> dict[str, Any]:
        initial_payload = read_required_mapping(payload, "initialState")
        fly = fly_aircraft(read_string(initial_payload, "aircraftType"))
        initial_state = read_geodetic_state(initial_payload, fly)
        asked = read_command(read_required_mapping(payload, "command"))
        duration_s = read_number(payload, "durationS", MIN_DURATION_S, MAX_DURATION_S)
        dt_s = read_number(payload, "dtS", MIN_DT_S, MAX_DT_S)
        # held: inside the boxes (read_command), the thrust at most the ceiling at the start
        command = Actuators(min(asked.thrust_fraction, thrust_ceiling(fly, initial_state)), asked.bank_rad,
                            asked.load_factor)

        comparison = compare_lag_dynamics(
            start=dict(lat=initial_state.latitude, lon=initial_state.longitude, alt=initial_state.altitude,
                       V=initial_state.V, psi=initial_state.psi, gamma=initial_state.gamma, mass=initial_state.m),
            command=command,
            actuators=start_actuators(command),
            airframe=fly.airframe,
            duration_s=duration_s,
            dt_s=dt_s,
        )

        indices = even_sample_indices(comparison.n_samples, MAX_SAMPLES)
        realized_duration = comparison.times_s[indices[-1]]
        multiplier = max(1, round(realized_duration / _TARGET_PLAYBACK_S))

        systems = _systems_payload()
        chart = _build_chart(comparison, indices)

        # Persist this run so it can be averaged with later runs.
        count = save_record(
            {
                "meta": {
                    "aircraftType": fly.aircraft.code,
                    "command": format_actuators(command),
                    "durationS": realized_duration,
                    "requestedDurationS": duration_s,
                    "dtS": dt_s,
                    "initialState": format_geodetic_state(initial_state, fly.aircraft.code),
                },
                "systems": systems,
                "chart": chart,
            },
            now_iso=iso(datetime.now(timezone.utc)),
        )

        return {
            "ok": True,
            "durationS": realized_duration,
            # The requested horizon — differs from durationS when the rollout truncated early (reached ground / left
            # the envelope), so the frontend can tell the user instead of silently showing less.
            "requestedDurationS": duration_s,
            "dtS": dt_s,
            "aircraftType": fly.aircraft.code,
            "command": format_actuators(command),
            "historyCount": count,
            "systems": systems,
            "playback": {
                "epochIso": iso(EPOCH),
                "multiplier": multiplier,
                "czml": _build_czml(comparison, indices, realized_duration, multiplier),
                # the reference B's state, for the live readout
                "samples": _reference_samples(comparison, indices, fly),
            },
            "chart": chart,
        }

    def history_count(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"ok": True, "historyCount": history_count()}

    def average(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        averaged = average_history()
        if averaged is None:
            raise NotFound("No comparison history to average yet.")
        return {
            "ok": True,
            "runCount": averaged["runCount"],
            "systems": _systems_payload(),
            "chart": averaged["chart"],
        }

    def clear(self, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        return {"ok": True, "historyCount": clear_history()}


# ── CZML assembly ─────────────────────────────────────────────────────────────

def _build_czml(comparison, indices, duration_s, multiplier) -> list[dict[str, Any]]:
    end_dt = EPOCH + timedelta(seconds=duration_s)
    packets: list[dict[str, Any]] = [
        document_packet(end_dt, multiplier, "AeroViz-4D Dynamics Comparison")
    ]
    for system in _SYSTEMS:
        packets.append(_system_packet(system, comparison, indices, duration_s))
    return packets


def _system_packet(system, comparison, indices, duration_s) -> dict[str, Any]:
    key = system["key"]
    path = comparison.paths[key]
    position_flat: list[float] = []
    for i in indices:
        p = path[i]
        position_flat.extend([comparison.times_s[i], p[1], p[0], p[2]])  # t, lon, lat, alt

    color = list(system["color"])
    is_ref = system["reference"]
    return {
        "id": f"{_ENTITY_PREFIX}{key}",
        "name": system["label"],
        "position": {
            "epoch": iso(EPOCH),
            "cartographicDegrees": position_flat,
            "interpolationAlgorithm": "LINEAR",
            "forwardExtrapolationType": "HOLD",
        },
        # A colored aircraft model per system (the frontend sets its orientation
        # along the path). Tinted with the system colour + a matching silhouette
        # so the four planes are distinguishable; the reference B is a touch
        # larger. Replaces the old plain point marker.
        "model": {
            "gltf": _AIRCRAFT_MODEL_URI,
            "scale": 1.0,
            "minimumPixelSize": 34 if is_ref else 28,
            "maximumScale": 20000,
            "color": {"rgba": color},
            "colorBlendMode": "MIX",
            "colorBlendAmount": 0.7,
            "silhouetteColor": {"rgba": color},
            "silhouetteSize": 2.0,
            "runAnimations": False,
        },
        "path": {
            "material": {"solidColor": {"color": {"rgba": color}}},
            "width": 4 if is_ref else 3,
            "leadTime": 0,
            "trailTime": duration_s,
            "resolution": 2,
        },
        "label": {
            "text": key,
            "font": "bold 13px sans-serif",
            "fillColor": {"rgba": color},
            "outlineColor": {"rgba": [15, 23, 42, 255]},
            "outlineWidth": 2,
            "style": "FILL_AND_OUTLINE",
            "verticalOrigin": "BOTTOM",
            "pixelOffset": {"cartesian2": [0, -14]},
        },
    }


# ── Reference-B sample series (for the Live-State readout) ─────────────────────

def _reference_samples(comparison, indices, fly) -> list[dict[str, Any]]:
    """The reference (B) trajectory's state at the sampled steps, with the actuators there (the same for every system),
    the thrust and the engines' ceiling there, and the lift and drag of the plant at them (`simulation_backend`'s own
    functions, as the live flight's snapshot)."""
    reference = comparison.paths[REFERENCE_KEY]
    samples: list[dict[str, Any]] = []
    for i in indices:
        lat, lon, alt, V, psi, gamma, m = reference[i]
        thrust_fraction, bank_rad, load_factor = comparison.actuators[i]
        state = GeodeticState(latitude=lat, longitude=lon, altitude=alt, V=V, psi=psi, gamma=gamma, m=m)
        cl, cd, lift_load = lift_and_drag(fly, state, load_factor)
        samples.append({
            "t": round(comparison.times_s[i], 4),
            "lon": lon,
            "lat": lat,
            "altM": alt,
            "speedMps": V,
            "headingDeg": math.degrees(psi) % 360.0,
            "flightPathDeg": math.degrees(gamma),
            "thrustFraction": thrust_fraction,
            "thrustN": thrust_fraction * fly.airframe.max_thrust_n,
            "thrustCeilingFraction": thrust_ceiling(fly, state),
            "bankDeg": math.degrees(bank_rad),
            "loadFactor": load_factor,
            "liftCoefficient": cl,
            "dragCoefficient": cd,
            "actualLoadFactor": lift_load,
        })
    return samples


# ── Chart payload ─────────────────────────────────────────────────────────────

def _build_chart(comparison, indices) -> dict[str, Any]:
    errs = error_series(comparison, indices, keys=CHART_KEYS)
    series = {
        key: {field: [round(v, 6) for v in errs[key][field]] for field in ERROR_FIELDS}
        for key in CHART_KEYS
    }
    final = {
        key: {field: round(errs[key][field][-1], 6) for field in ERROR_FIELDS}
        for key in CHART_KEYS
    }
    return {
        "distanceKm": [round(comparison.dist_m[i] / 1000.0, 5) for i in indices],
        "timeS": [round(comparison.times_s[i], 4) for i in indices],
        "series": series,
        "final": final,
    }
