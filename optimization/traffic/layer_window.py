"""A traffic window of the shared window layer as the optimizer flies it (architecture plan step 4.5b).

The windows are data, built once below every method (`traffic_windows`: who may be commanded, who joins, who is taken
over, the kinds, the scene); the optimizer reads them as the two-tier model reads them and keeps only its own steps.
From a layer `traffic_windows.scene.Window` this module makes what the optimizer's block flies (``traffic.block``):

* **the commanded scenarios** — each commanded aircraft from the time it is commanded (t0, the anchor's first predicted
  step, for the anchor and a taken-over aircraft; its own first predicted step, as its window moves it, for one that
  joins), built from its record's 2 s rows from that time on (`flight_scenarios.build.scenario_from_rows`: the
  optimizer's own start fit, the record's type, the runway's published threshold). The optimizer computes its own start
  state; it never reads the two-tier start. Window B's anchor flies its rows from t0 on moved as the layer moves its
  record (a turn about the airport reference, a raise, a stretch about t0 by the speed scale; one form,
  `traffic_windows.motion.moved_positions`), so its start is fitted on the moved rows;
* **the recorded traffic** — every flight of the window's scene in the air from the earliest start to the latest start
  plus the longest flight (``horizon_s``), as the window's kind moves it, on its 2 s rows (`flight_of_record`); a
  commanded aircraft's record too, which the block replays before its start. Window B's anchor is its moved record,
  which ends at t0 (`traffic_windows.kinds.judged_window`: the layer keeps no row of it after its start);
* **the runway targets** — each candidate runway of the airport, the published threshold
  (`flight_scenarios.runway_target.published_runway_target`).

A commanded aircraft the optimizer cannot build is refused by name (`NoAircraftDynamics`): rule 1 of the window rules
admits only a flight with a flight model, so such a flight is a defect of the layer, not a case to count.

Differences from the roster scene this replaces (`traffic.aligned`, `traffic.kinds`, deleted): the traffic is the
instruction artefact's flights (a flight the harvest kept and the artefact did not is not in the window), each on its
2 s rows; a commanded aircraft starts at a row of its record (no interpolation: the rows and the Δ grid are both on even
UTC seconds); every candidate runway's target is given, not only those the split's flights land on.

**A pinned runway** (the Solve view's edit, ``runways``): a commanded aircraft given another candidate runway than the
one it landed on flies to that runway's threshold, and its record names that runway too, so it is named as a flight
landing there (the block finds a commanded aircraft's record by its scenario's name).

**Across processes** (the Solve view's job): `OptimizerWindow.to_json` writes a window as JSON values and
`OptimizerWindow.from_json` reads it back unchanged; ``scene_keys`` gives each flight's name in the window layer back.

**Names.** A flight is named as the optimizer has always named it: `trajectory_data_process.identity.flight_key` of its
callsign, runway, ``icao24`` and landing time (`identity_of`; the artefact holds the flight by that key, and
`identity.key_fields` gives the fields back). A flight the window moves in time (window A's inserted copy, window D's
leader, a compressed window's flights) keeps its callsign and ``icao24`` and lands at its moved time, so it is a new
name, and its records cannot overwrite its original's. The scenario and the traffic name a commanded aircraft alike.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from flight_scenarios import FlightScenario
from flight_scenarios.build import scenario_from_rows
from trajectory_data_process.identity import ARRIVAL, flight_key, key_fields
from flight_scenarios.runway_target import published_runway_target
from trajectory_data_process.harvest.utc import iso_utc_ms, parse_iso_utc_s
from traffic_windows.kind_names import INSERTED_SUFFIX, MOVED_START
from traffic_windows.kinds import judged_window
from traffic_windows.motion import NO_MOVE, Move, moved_positions
from traffic_windows.record import WindowRecord, split_scene_key, window_record
from traffic_windows.recorded import Recorded
from traffic_windows.scene import Window
from vocabulary.airport import AirportGeometry
from vocabulary.signals import FlightSignals

from .scene import RecordedFlight, Traffic


@dataclass(frozen=True)
class OptimizerWindow:
    """One window ready to fly (module docstring): its record, its commanded scenarios in the record's order, the
    traffic that can share it, and each flight's scene key (the window layer's name) by the name the optimizer gives
    it."""

    record: WindowRecord
    scenarios: tuple[FlightScenario, ...]
    traffic: Traffic
    scene_keys: Mapping[str, str]

    @property
    def label(self) -> str:
        """A name for the window: its anchor and span (one anchor can anchor windows of several spans)."""
        return f"{split_scene_key(self.record.anchor)[1]}_L{self.record.span_s:g}"

    def to_json(self) -> dict[str, Any]:
        """The window as JSON values (module docstring, "Across processes")."""
        return {"record": self.record.to_json(), "scenarios": [s.to_dict() for s in self.scenarios],
                "traffic": self.traffic.to_json(), "scene_keys": dict(self.scene_keys)}

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "OptimizerWindow":
        """A window as `to_json` writes it."""
        return cls(WindowRecord.from_json(data["record"]),
                   tuple(FlightScenario.from_dict(s) for s in data["scenarios"]), Traffic.from_json(data["traffic"]),
                   dict(data["scene_keys"]))


def runway_targets(geometry: AirportGeometry) -> dict[str, dict]:
    """Each candidate runway of ``geometry``'s airport and its published threshold target, in the candidates' order."""
    return {c.ident: published_runway_target(geometry.code, c.ident) for c in geometry.candidates}


def shifted_iso(value: str, shift_s: float) -> str:
    """The UTC time ``value`` (ISO, ``Z``, with or without milliseconds) ``shift_s`` later, in the same form."""
    moved = datetime.fromtimestamp(parse_iso_utc_s(value), timezone.utc) + timedelta(seconds=shift_s)
    if "." in value:
        return moved.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
    return moved.strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class Identity:
    """A layer flight as the optimizer names it: the fields `trajectory_data_process.identity.flight_key` builds its name from
    (a manifest flight's), and its ICAO type."""

    callsign: str
    icao24: str
    runway: str
    landing_time_utc: str
    typecode: str | None

    @property
    def flight_key(self) -> str:
        return flight_key({"id": self.callsign, "runway": self.runway, "icao24": self.icao24,
                           "landing_time_utc": self.landing_time_utc}, 0)


def identity_of(record: Recorded, geometry: AirportGeometry, signals: Mapping[str, FlightSignals]) -> Identity:
    """The identity of layer flight ``record`` (module docstring): the callsign and ``icao24`` its key holds
    (`identity.key_fields`), its landed runway, its landing time as the artefact writes it, moved as the window moves
    the record (a moved copy, and window A's inserted copy ``<flight>+inserted``, so get a name of their own, as a moved
    manifest flight would), and its type; all from its flight's signals (an inserted copy's: its flight's). A flight
    not moved whose name is not its key is refused by name."""
    source = signals[record.key.removesuffix(INSERTED_SUFFIX)]
    key = split_scene_key(source.dataset_id)[1]
    fields = key_fields(key)
    shift_s = round(record.landing_s - parse_iso_utc_s(source.landing_time_utc), 3)
    found = Identity(fields["id"], fields["icao24"], geometry.candidates[record.runway_index].ident,
                     shifted_iso(source.landing_time_utc, shift_s), source.typecode)
    if shift_s == 0.0 and record.key == source.dataset_id and found.flight_key != key:
        raise ValueError(f"{source.dataset_id}: its landing time {source.landing_time_utc} and runway "
                         f"{found.runway} do not build its key")
    return found


def flight_of_record(record: Recorded, geometry: AirportGeometry, identity: Identity) -> RecordedFlight:
    """``record`` (a layer flight on its 2 s rows, airport frame, MSL) as the optimizer's recorded flight: its name
    (``identity``, `identity_of`: the name its scenario carries when it is commanded), each row's UTC time, latitude and
    longitude (`AirportENUFrame.latlon_from_horizontal`, the frame's exact inverse) and height; its landed runway; its
    ICAO type (the wake category the separation rules read); at each row its R and G as the window's scene gives them
    to the two-tier judge (`Recorded.runway_in_force`, the record's G; a commanded aircraft's G is cleared by the
    layer)."""
    lat, lon = geometry.frame.latlon_from_horizontal(record.e_m, record.n_m)
    rows = len(record.e_m)
    in_force = tuple(None if k < 0 else geometry.candidates[k].ident
                     for k in (record.runway_in_force(row) for row in range(rows)))
    return RecordedFlight(identity.flight_key, identity.runway, identity.typecode,
                          record.start_s + record.step_s * np.arange(rows), np.asarray(lat, dtype=float),
                          np.asarray(lon, dtype=float), np.asarray(record.height_m, dtype=float), in_force,
                          np.asarray(record.go_around, dtype=bool), ARRIVAL, None)


def traffic_flight(record: Recorded, geometry: AirportGeometry) -> RecordedFlight:
    """A departure or ``other`` track of the window's scene (``record``, `traffic_windows.recorded.traffic_track`) as
    the optimizer's recorded flight (design `docs/data_pipe/traffic_windows/recorded_traffic_kinds.md` S7): named by
    its recorded key (`trajectory_data_process.identity.recorded_key`, the scene key's flight part), its rows' UTC times,
    latitude, longitude and height; no runway, R none at every row, its G (false, `traffic_track`), its type (none), its kind and a
    departure's runway and lift-off. Never commanded, never a landing slot."""
    if record.arrival:
        raise ValueError(f"{record.key} is an arrival: `flight_of_record` names it")
    lat, lon = geometry.frame.latlon_from_horizontal(record.e_m, record.n_m)
    rows = len(record.e_m)
    return RecordedFlight(split_scene_key(record.key)[1], None, record.typecode,
                          record.start_s + record.step_s * np.arange(rows), np.asarray(lat, dtype=float),
                          np.asarray(lon, dtype=float), np.asarray(record.height_m, dtype=float), (None,) * rows,
                          np.asarray(record.go_around, dtype=bool), record.kind, record.departure_runway,
                          record.liftoff_s)


def commanded_scenario(record: Recorded, start_s: float, geometry: AirportGeometry, identity: Identity, *,
                       move: Move = NO_MOVE) -> FlightScenario:
    """The scenario of commanded aircraft ``record`` from ``start_s`` (a row of its record): its rows from that row on,
    moved by ``move`` about that row (`traffic_windows.motion.moved_positions`, window B's start; module docstring)."""
    first = record.row_at(start_s)
    e, n, h = moved_positions(*(np.asarray(v[first:], dtype=float) for v in (record.e_m, record.n_m, record.height_m)),
                              0, move)
    lat, lon = geometry.frame.latlon_from_horizontal(e, n)
    waypoints = np.column_stack([record.step_s * np.arange(len(e)), lon, lat, h]).tolist()
    return scenario_from_rows(waypoints, callsign=identity.callsign, icao24=identity.icao24, airport=geometry.code,
                              runway=identity.runway, typecode=identity.typecode, entry_time_utc=iso_utc_ms(start_s),
                              landing_time_utc=identity.landing_time_utc)


def optimizer_window(window: Window, signals: Mapping[str, FlightSignals], targets: Mapping[str, dict], *,
                     step_s: float, horizon_s: float,
                     runways: Mapping[str, str] = MappingProxyType({})) -> OptimizerWindow:
    """``window`` as the optimizer flies it (module docstring). ``signals`` are the split's by key (types, and window
    B's moved record); ``targets`` the airport's runway targets (`runway_targets`); ``step_s`` the step of the words
    (window B's move is the layer's on that grid); ``horizon_s`` how long after a start a recorded aircraft can still
    share the window (the solver's ``max_duration``); ``runways`` a pinned runway by a commanded aircraft's scene key
    (module docstring; none: each flies to the runway it landed on). A pin on a flight not commanded, or to a runway
    without a target, is refused by name."""
    geometry, record = window.scene.geometry, WindowRecord.from_json(window_record(window))
    t0 = window.first_step_s
    keys = [r.key for r in window.commanded_all]
    wrong = {k: r for k, r in runways.items() if k not in keys or r not in targets}
    if wrong:
        raise ValueError(f"{record.anchor}: pinned runways {wrong} name no commanded aircraft or no runway of "
                         f"{sorted(targets)}")
    identities = {}
    for r in window.commanded_all:
        found = identity_of(r, geometry, signals)
        identities[r.key] = replace(found, runway=runways[r.key]) if r.key in runways else found
    starts = [t0 if r.first_step_s <= t0 + 1e-6 else r.first_step_s for r in window.commanded_all]
    moves = [Move.of(window.start_move) if window.kind == MOVED_START else NO_MOVE] + [NO_MOVE] * len(window.joined)
    scenarios = [commanded_scenario(r, start, geometry, identities[r.key], move=move)
                 for r, start, move in zip(window.commanded_all, starts, moves)]
    if window.scene.judge.departure_holding_s is not None:
        raise ValueError(f"the optimizer does not fly departures before their lift-off yet (judge contract "
                         f"{window.scene.judge.name!r}; the user 2026-11-24: refused until it is built)")
    judged = judged_window(window, signals, step_s)     # window B: its anchor's moved record, which ends at t0
    commanded = {r.key: r for r in judged.commanded_all}
    begin, end = min(starts), max(starts) + horizon_s
    others = [f for f in window.scene.between(begin, end) if f.key not in commanded]
    for f in others:
        if f.arrival:
            identities[f.key] = identity_of(f, geometry, signals)
    flights = [flight_of_record(f, geometry, identities[f.key]) if f.arrival else traffic_flight(f, geometry)
               for f in (*commanded.values(), *others)]
    return OptimizerWindow(record, tuple(scenarios), Traffic(geometry, tuple(flights), dict(targets), window.commanded.step_s,
                                                                   window.scene.judge.name),
                           {flight.flight_key: f.key for flight, f in zip(flights, (*commanded.values(), *others))})
