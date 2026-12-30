"""Select a bounded observed-flight roster and return playback-ready metadata + CZML.

The browser must never parse the airport-wide ``trajectories.czml`` before it
can apply its sample count: KRDU's canonical artifact is larger than V8's
single-string limit. This backend reads the small harvest manifest first,
filters the complete eligible roster by runway and terminal verdict, samples
exactly once, and opens only the selected per-flight source records.

Two windows of the same measurement are served, chosen by ``window``:

``full``
    The complete reconstructed track, from the first received state vector.
    This is what the Evaluation/Ground Truth layer shows and what ``trajectories.czml``
    contains. Only the flights a model can fly are served (`_flyable`, user 2026-11-14):
    the published observed report holds only those (the harvest's
    ``evaluate_observed``), so the layer's flights, verdicts and counts are the
    report's.
``arrival``
    The model arrival slice only — terminal-ring entry to the landing anchor (the
    sample after a measured threshold crossing, arrivals v7) —
    with time rebased so ``t = 0`` is the entry. This is the window every
    modeling artifact lives in, so it is the one the comparison overlay's
    reference must use: an optimizer/prediction group's ``t = 0`` is the entry,
    while a full track's ``t = 0`` is the first reception, a median 45 s and
    5 km earlier. Drawn against each other on one clock, the group renders that
    far ahead of the reference it is supposed to be compared with.

The slice is taken at READ time. ``tracks/`` is the canonical measurement store
and is never edited (the same rule the altitude-outlier repair follows), and no
derived artifact is written: the comparison reference is served live from here.

What a request reads is kept for the next (2026-11-04, the user: "后端按航班缓存"): each window's roster, by its
manifest's signature (re-read when the manifest changes), and each flight read, in a compact form (its waypoints a
flat ``array('d')``: ~17 KB a flight against ~106 KB as Python lists), the last ``FLIGHTS_KEPT``; a flight kept under
another manifest signature is read again. The rosters are kept for every airport asked (KRDU: 19 MB the ``full``
window, 26 MB ``arrival``; the five live airports ~0.2 GB with both). The tracks themselves are never edited (``tracks/`` is append-only and
read through the manifest), so the manifest's signature is the store's.

The observed evaluation report is large too. It is parsed and cached server-side;
the response carries only the selected flights' verdicts and the small aggregate
needed by the Ground Truth UI. The browser downloads the full report only on an
explicit Details request.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import threading
from array import array
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from collections.abc import Sequence
from typing import Any

from aeroviz_backend import paths
from aeroviz_backend.http_errors import NotFound, Refused
from data_roots import HARVEST_ROOT, HELD_OUT_HARVEST_ROOT, PUBLISHED_AIRPORTS_ROOT
from aircraft.identity import get_default_identity_resolver
from flight_scenarios.identity import flight_key
from flight_scenarios.scenario import airframe_refusal
from generate_czml import build_czml
from trajectory_data_process.harvest.arrivals import (
    arrival_manifest_path,
    load_arrival_flights,
)
from trajectory_data_process.harvest.czml import observed_czml_flights
from trajectory_data_process.harvest.store import HarvestPaths, read_manifest


DEFAULT_HARVEST_ROOT = HARVEST_ROOT
#: Where an airport's harvest is looked for: the live root, then the held-out airports' (KAUS, TD27). The view only
#: reads them; the training airport lists read the live root alone, so a held-out airport stays out of training.
DEFAULT_HARVEST_ROOTS = (HARVEST_ROOT, HELD_OUT_HARVEST_ROOT)
DEFAULT_EVALUATION_ROOT = PUBLISHED_AIRPORTS_ROOT
DEFAULT_LIMIT = 200
MAX_TRAJECTORIES_PER_RESPONSE = 1000
#: Flights kept read (module docstring): ~17 KB each, ~70 MB; KRDU alone has 24,260 assigned flights.
FLIGHTS_KEPT = 4000
# v2 carries ``trackWindow``. The bump is load-bearing rather than cosmetic: a v1
# backend ignores an unknown ``window`` argument and answers a comparison-reference
# request with full tracks, which is exactly the misalignment this contract exists
# to prevent — and it would look like a rendering quirk, not a version skew.
RESPONSE_SCHEMA_VERSION = "observed-trajectories-v2"
TRACK_WINDOW_FULL = "full"
TRACK_WINDOW_ARRIVAL = "arrival"
_TRACK_WINDOWS = (TRACK_WINDOW_FULL, TRACK_WINDOW_ARRIVAL)
_START_DT = datetime(2026, 4, 1, 8, 0, 0, tzinfo=timezone.utc)
_RUNWAY_RE = re.compile(r"^[0-9]{2}[LRC]?$")
_VERDICTS = {"pass", "fail", "undecided"}


@dataclass(frozen=True)
class _ObservedEvaluation:
    by_flight_key: dict[str, str]
    summary: dict[str, Any] | None


class ObservedTrajectoryBackend:
    def __init__(
        self,
        *,
        harvest_roots: Sequence[Path] = DEFAULT_HARVEST_ROOTS,
        evaluation_root: Path = DEFAULT_EVALUATION_ROOT,
        max_trajectories: int = MAX_TRAJECTORIES_PER_RESPONSE,
    ) -> None:
        self.harvest_roots = tuple(Path(root) for root in harvest_roots)
        self.evaluation_root = Path(evaluation_root)
        self.max_trajectories = int(max_trajectories)
        self._evaluation_cache: dict[
            str, tuple[int, int, _ObservedEvaluation | None]
        ] = {}
        # (airport, window) → (manifest signature, rows); (airport, window, flight key) → (signature, compact flight)
        self._rosters: dict[tuple[str, str], tuple[tuple[int, int], list[dict[str, Any]]]] = {}
        self._flights: OrderedDict[tuple[str, str, str], tuple[tuple[int, int], dict[str, Any]]] = OrderedDict()
        self._lock = threading.Lock()
        if self.max_trajectories < 1:
            raise ValueError("max_trajectories must be positive")

    def _harvest_paths(self, code: str) -> HarvestPaths:
        """The harvest of ``code``: the one root (`harvest_roots`) that holds its track manifest. An airport in two roots
        is refused by name (a held-out airport is never in the live root, TD27); in none, the first root's paths, whose
        missing manifest answers `NotFound`."""
        holding = [HarvestPaths(root, code) for root in self.harvest_roots if HarvestPaths(root, code).manifest.is_file()]
        if len(holding) > 1:
            raise Refused(f"{code} has a harvest in more than one root: {', '.join(str(p.airport) for p in holding)}")
        return holding[0] if holding else HarvestPaths(self.harvest_roots[0], code)

    def query(
        self,
        airport: str,
        *,
        runway: str | None = None,
        verdict: str | None = None,
        limit: int = DEFAULT_LIMIT,
        seed: int = 0,
        flight_keys: Sequence[str] | None = None,
        window: str | None = None,
    ) -> dict[str, Any]:
        code = _require_airport(airport)
        runway_ident = _normalize_runway(runway)
        verdict_filter = _normalize_verdict(verdict)
        track_window = _normalize_window(window)
        requested_limit = int(limit)
        if requested_limit < 0 or requested_limit > self.max_trajectories:
            raise Refused(
                f"limit must be between 0 and {self.max_trajectories}"
            )
        requested_keys = _normalize_flight_keys(
            flight_keys,
            max_trajectories=self.max_trajectories,
        )

        harvest_paths = self._harvest_paths(code)
        signature = _signature(_manifest_path(harvest_paths, track_window))
        eligible = self._roster(harvest_paths, track_window, signature, runway_ident)

        evaluation = self._evaluation(code)
        if verdict_filter is not None and evaluation is None:
            raise Refused(f"{code} has no observed evaluation: a verdict filter cannot be applied")
        counts = {"pass": 0, "fail": 0, "undecided": 0}
        matched = 0
        if evaluation is not None:
            for row in eligible:
                key = str(row["flight_key"])
                published = evaluation.by_flight_key.get(key)
                if published is not None:
                    matched += 1
                counts[published or "undecided"] += 1
            if verdict_filter is not None:
                eligible = [
                    row
                    for row in eligible
                    if evaluation.by_flight_key.get(str(row["flight_key"]), "undecided")
                    == verdict_filter
                ]

        if requested_keys is not None:
            eligible_by_key = {
                str(row["flight_key"]): row
                for row in eligible
            }
            missing = [key for key in requested_keys if key not in eligible_by_key]
            if missing:
                preview = ", ".join(missing[:3])
                suffix = "" if len(missing) <= 3 else f" (+{len(missing) - 3} more)"
                raise Refused(
                    f"{len(missing)} requested flight_key value(s) were not found in "
                    f"{code} {runway_ident or 'eligible arrivals'}: {preview}{suffix}"
                )
            selected = [eligible_by_key[key] for key in requested_keys]
        elif requested_limit == 0:
            if len(eligible) > self.max_trajectories:
                raise Refused(
                    f"{code} {runway_ident or 'all runways'} has {len(eligible)} "
                    "trajectories, which exceeds the safe response maximum of "
                    f"{self.max_trajectories}; request a positive limit"
                )
            selected = eligible
        elif requested_limit < len(eligible):
            selected = _stable_sample(
                eligible,
                requested_limit,
                airport=code,
                runway=runway_ident,
                seed=int(seed),
            )
        else:
            selected = eligible

        flights = self._window_flights(harvest_paths, track_window, signature, selected)
        czml = build_czml(flights, _START_DT)
        verdicts = None
        if evaluation is not None:
            verdicts = {
                "counts": counts,
                "byFlightId": {
                    str(row["flight_key"]): evaluation.by_flight_key.get(
                        str(row["flight_key"]), "undecided"
                    )
                    for row in selected
                },
                "matched": matched,
                "total": sum(counts.values()),
            }
        return {
            "schemaVersion": RESPONSE_SCHEMA_VERSION,
            "trackWindow": track_window,
            "czml": czml,
            "verdicts": verdicts,
            "evaluation": evaluation.summary if evaluation is not None else None,
        }

    def _roster(
        self, paths: HarvestPaths, window: str, signature: tuple[int, int], runway_ident: str | None,
    ) -> list[dict[str, Any]]:
        """`_roster`'s rows, read once a manifest signature."""
        key = (paths.code, window)
        with self._lock:
            kept = self._rosters.get(key)
        if kept is None or kept[0] != signature:
            kept = (signature, _roster(paths, window))
            with self._lock:
                self._rosters[key] = kept
        rows = kept[1]
        return rows if runway_ident is None else [row for row in rows if str(row["runway"]).upper() == runway_ident]

    def _window_flights(
        self, paths: HarvestPaths, window: str, signature: tuple[int, int], selected: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """`_window_flights`, reading only the flights not kept under ``signature``; in request order."""
        keys = [str(row["flight_key"]) for row in selected]
        found: dict[str, dict[str, Any]] = {}
        with self._lock:
            for key in keys:
                kept = self._flights.get((paths.code, window, key))
                if kept is not None and kept[0] == signature:
                    self._flights.move_to_end((paths.code, window, key))
                    found[key] = kept[1]
        missing = [row for row, key in zip(selected, keys) if key not in found]
        if missing:
            read = {str(row["flight_key"]): _compact(flight)
                    for row, flight in zip(missing, _window_flights(paths, window, missing), strict=True)}
            found.update(read)
            with self._lock:
                for key, flight in read.items():
                    self._flights[(paths.code, window, key)] = (signature, flight)
                    self._flights.move_to_end((paths.code, window, key))
                while len(self._flights) > FLIGHTS_KEPT:
                    self._flights.popitem(last=False)
        return [_expanded(found[key]) for key in keys]

    def _evaluation(self, airport: str) -> _ObservedEvaluation | None:
        path = (
            self.evaluation_root
            / airport
            / "comparison"
            / "observed"
            / "evaluation_report.json"
        )
        try:
            stat = path.stat()
        except OSError:
            return None
        signature = (stat.st_mtime_ns, stat.st_size)
        cached = self._evaluation_cache.get(airport)
        if cached is not None and cached[:2] == signature:
            return cached[2]

        evaluation: _ObservedEvaluation | None = None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                rows = payload.get("trajectories")
            else:
                rows = None
            if (
                isinstance(payload, dict)
                and payload.get("subject") == "observed"
                and isinstance(rows, list)
            ):
                by_flight_key: dict[str, str] = {}
                for row in rows:
                    if not isinstance(row, dict) or not isinstance(
                        row.get("flight_key"), str
                    ):
                        continue
                    raw_verdict = row.get("verdict")
                    if raw_verdict == "indeterminate":
                        by_flight_key[row["flight_key"]] = "undecided"
                    elif raw_verdict in {"pass", "fail"}:
                        by_flight_key[row["flight_key"]] = raw_verdict
                evaluation = _ObservedEvaluation(
                    by_flight_key=by_flight_key,
                    summary=_evaluation_summary(payload),
                )
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            evaluation = None

        self._evaluation_cache[airport] = (*signature, evaluation)
        return evaluation


def _roster(paths: HarvestPaths, window: str) -> list[dict[str, Any]]:
    """The flights a window can serve, read from the manifest that DEFINES that window.

    ``full`` is rostered by ``tracks/manifest.json`` (every assigned landing a model can
    fly, `_flyable`) and ``arrival`` by ``arrivals/manifest.json`` (the model-ready subset:
    assigned, with a published TCH and glidepath, cropped to the final terminal entry).
    Taking the arrival window's roster from the tracks manifest would offer flights that
    have no arrival slice at all, and the loader would then raise on a request the caller
    had every reason to believe was valid. The arrival window keeps every flight: it is
    the reference of whatever a method predicted, and a position-only predictor reads
    flights no model can fly.
    """
    if window == TRACK_WINDOW_ARRIVAL:
        manifest = json.loads(
            arrival_manifest_path(paths).read_text(encoding="utf-8")
        )
        rows = list(manifest["records"])
    else:
        rows = [
            row
            for row in read_manifest(paths)["records"]
            if row["outcome"] == "assigned" and _flyable(row["icao24"])
        ]
    return rows


def _flyable(icao24: str) -> bool:
    """Whether a model can fly the aircraft ``icao24``: `airframe_refusal` of its type by the identity resolver the
    observed records name their type by (`flight_scenarios.build.resolve_airframe`), the rule of the published
    observed report (the harvest's ``observed.flyable_refusal``)."""
    typecode = get_default_identity_resolver().resolve(declared_type=None, icao24=icao24).typecode
    return airframe_refusal(typecode) is None


def _manifest_path(paths: HarvestPaths, window: str) -> Path:
    """The manifest that defines ``window`` (`_roster`)."""
    return arrival_manifest_path(paths) if window == TRACK_WINDOW_ARRIVAL else paths.manifest


def _signature(path: Path) -> tuple[int, int]:
    """The manifest's (mtime, size); an airport without one is `NotFound`."""
    try:
        stat = path.stat()
    except FileNotFoundError:
        raise NotFound(f"no manifest {path}") from None
    return stat.st_mtime_ns, stat.st_size


_WAYPOINT_KEYS = ("waypoints", "extrapolated_waypoints")


def _compact(flight: dict[str, Any]) -> dict[str, Any]:
    """``flight`` with its waypoint lists as flat ``array('d')`` of [t, lon, lat, height] fours (refused otherwise)."""
    out = dict(flight)
    for name in _WAYPOINT_KEYS:
        if name in flight:
            if any(len(waypoint) != 4 for waypoint in flight[name]):
                raise ValueError(f"{flight_key(flight, 0)}: a {name} row is not [t, lon, lat, height]")
            out[name] = array("d", (value for waypoint in flight[name] for value in waypoint))
    return out


def _expanded(flight: dict[str, Any]) -> dict[str, Any]:
    """`_compact` undone: each waypoint a 4-tuple (what `build_czml` reads)."""
    out = dict(flight)
    for name in _WAYPOINT_KEYS:
        if name in flight:
            values = iter(flight[name])
            out[name] = list(zip(values, values, values, values))
    return out


def _window_flights(
    paths: HarvestPaths,
    window: str,
    selected: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Renderer-ready flight dicts for ``selected``, in request order.

    The arrival window goes through ``load_arrival_flights`` — the SAME loader the
    scenario, optimizer and training paths use — rather than re-slicing here. That is the
    whole point: the reference cannot drift from the data the model was fed, because there
    is no second implementation of the slice to drift from. It also inherits the loader's
    source-hash check and identity round trip for free.

    No fitted threshold extension is attached in the arrival window: the reference is the
    measured slice, matching what the model consumed and what the evaluation graded.
    """
    if window != TRACK_WINDOW_ARRIVAL:
        return list(observed_czml_flights(paths, selected))
    keys = [str(row["flight_key"]) for row in selected]
    flights = load_arrival_flights(
        arrival_manifest_path(paths), include_flight_keys=set(keys)
    )
    by_key = {flight_key(flight, 0): flight for flight in flights}
    return [by_key[key] for key in keys]


def _normalize_window(value: str | None) -> str:
    if value is None or not str(value).strip():
        return TRACK_WINDOW_FULL
    window = str(value).strip().lower()
    if window not in _TRACK_WINDOWS:
        raise Refused(f"window must be one of {', '.join(_TRACK_WINDOWS)}")
    return window


def _require_airport(value: str) -> str:
    """``value`` itself when it is an airport code (`paths.AIRPORT_CODE`: upper case, as the page sends it); anything
    else is refused, never normalised (audit D4: the three endpoints' rules differed)."""
    if not paths.AIRPORT_CODE.fullmatch(value):
        raise Refused("airport must be a 3-4 character ICAO-style code")
    return value


def _evaluation_summary(payload: dict[str, Any]) -> dict[str, Any] | None:
    total = payload.get("total")
    counts = payload.get("verdict_counts")
    observed = payload.get("observed")
    lateral = payload.get("lateral_m")
    vertical = payload.get("vertical_m")
    if not _non_negative_int(total) or not isinstance(counts, dict):
        return None
    if not all(
        _non_negative_int(counts.get(key))
        for key in ("pass", "fail", "indeterminate")
    ):
        return None
    if observed is not None and (
        not isinstance(observed, dict)
        or not _finite_number(observed.get("event_estimated_rate"))
    ):
        return None
    if lateral is not None and (
        not isinstance(lateral, dict) or not _finite_number(lateral.get("mean"))
    ):
        return None
    if vertical is not None and (
        not isinstance(vertical, dict) or not _finite_number(vertical.get("mean_abs"))
    ):
        return None
    return {
        "total": total,
        "verdict_counts": counts,
        "observed": observed,
        "lateral_m": lateral,
        "vertical_m": vertical,
    }


def _non_negative_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _normalize_runway(value: str | None) -> str | None:
    if value is None or not str(value).strip():
        return None
    ident = str(value).strip().upper()
    if not _RUNWAY_RE.fullmatch(ident):
        raise Refused("runway must look like 05, 05L, 23R, or 32")
    return ident


def _normalize_verdict(value: str | None) -> str | None:
    if value is None or not str(value).strip() or str(value).strip().lower() == "all":
        return None
    verdict = str(value).strip().lower()
    if verdict not in _VERDICTS:
        raise Refused("verdict must be all, pass, fail, or undecided")
    return verdict


def _normalize_flight_keys(
    values: Sequence[str] | None,
    *,
    max_trajectories: int,
) -> list[str] | None:
    if values is None:
        return None
    keys = [str(value).strip() for value in values]
    if not keys or any(not key for key in keys):
        raise Refused("flight_key values must be non-empty")
    if len(keys) > max_trajectories:
        raise Refused(
            f"at most {max_trajectories} flight_key values may be requested"
        )
    if len(set(keys)) != len(keys):
        raise Refused("duplicate flight_key values are not allowed")
    return keys


def _stable_sample(
    rows: list[dict[str, Any]],
    count: int,
    *,
    airport: str,
    runway: str | None,
    seed: int,
) -> list[dict[str, Any]]:
    material = f"{airport}|{runway or '*'}|{seed}".encode("utf-8")
    stable_seed = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    return random.Random(stable_seed).sample(rows, count)
