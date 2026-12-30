"""The identity of the edge features, checked by behaviour, as the labeller's and the executor's are: fixed reference
scenes give the same tokens. The reference holds, for each of its steps, the inputs of `edges.tokens` (the commanded
aircraft and the other aircraft at the step (a departure's first turn too: v3), their airport, and what the judge's scene
of them reads that they alone do not hold: each one's "established" and the releases, `traffic_windows.judge.traffic_of`), the judge contract of its
windows and the tokens written with the code; the check reads them again (`require_conforming_edges`) and refuses a
difference — in the tests, by the `conformance` runner (``--edges``) and at a campaign's start, not in every process
that computes tokens (the user, 2026-11-16). No digest of code.

The reference steps come from windows of the train days drawn with seed 1337 (`reference_steps`): the commanded
aircraft on its own record, its runway R in force after its first predicted step, at its first predicted step and
every `REFERENCE_EVERY_S` after it while its record lasts; the windows' recorded traffic is the census's
(``recorded_traffic``: with departures, their tokens are checked too).

Design: post_training.md §4; outline.md (D21); vocabulary.md §7 (D73).
"""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from vocabulary.airport import AirportGeometry
from vocabulary.masks.procedure import Final
from io_utils import write_bytes_atomic
from traffic_scene.judge_rules import contract as judge_contract
from trajectory_data_process.identity import ARRIVAL
from ts_transformer.post.edges import EDGES_SCHEMA, TOKEN_FEATURES, tokens
from traffic_windows.judge import joined, scene_position_at, traffic, traffic_of
from traffic_windows.recorded import AircraftAt
from traffic_windows.runways import airport_separation
from traffic_windows.scene import Window

EDGES_REFERENCE_SCHEMA = "post-edges-reference-v3"
#: The windows of each airport in a reference, and the time between two of a window's reference steps, s.
REFERENCE_WINDOWS, REFERENCE_EVERY_S = 10, 60.0
REFERENCE_SEED = 1337
#: The largest difference of a token feature from its reference (the features are of order 1; float32 tokens).
TOLERANCE = 1e-6
_FIELDS = {"schema", "edges_schema", "features", "step_s", "judge", "geometries", "airport", "offsets", "own_at",
           "own_before", "own_known", "own_runway", "own_category", "own_established", "at", "before", "known",
           "runway", "category", "kind", "departure_runway", "since_liftoff_s", "departure_turn_deg", "established",
           "release_offsets", "releases", "tokens"}


@dataclass(frozen=True)
class ReferenceStep:
    """A reference step: the commanded aircraft and the others, each one's "established" (the commanded aircraft's
    first) and the releases ``[N, N]`` of the two together (`traffic_windows.judge.releases`)."""

    airport: str
    own: AircraftAt
    others: AircraftAt
    established: np.ndarray
    releases: np.ndarray


@dataclass(frozen=True)
class Checked:
    steps: int
    tokens: int
    max_difference: float


def reference_steps(windows: Sequence[Window], rng: np.random.Generator, finals: Mapping[str, Sequence[Final]],
                    step_s: float, per_airport: int = REFERENCE_WINDOWS, every_s: float = REFERENCE_EVERY_S
                    ) -> list[ReferenceStep]:
    """``per_airport`` windows of each airport (drawn by ``rng``, in the airports' order) and their reference steps
    (module docstring), with the judge's scene of each (`traffic_windows.judge.traffic`: ``finals`` by airport, the
    release from the window's records)."""
    by_airport: dict[str, list[Window]] = {}
    for window in windows:
        by_airport.setdefault(window.scene.geometry.code, []).append(window)
    out = []
    for code in sorted(by_airport):
        items = by_airport[code]
        separation = airport_separation(items[0].scene.geometry)
        for k in sorted(rng.choice(len(items), size=min(per_airport, len(items)), replace=False)):
            window = items[int(k)]
            own, interval = window.commanded, window.scene.interval_s
            position_at = scene_position_at(window.scene, window.commanded_all)
            time_s = window.first_step_s
            while time_s <= own.end_s:
                step = (AircraftAt.of([own.at_step(time_s, interval)]), window.scene.others_at(time_s, own.key))
                scene = traffic(joined(*step), window.scene.geometry, separation, finals[code], step_s,
                                time_s=time_s, position_at=position_at)
                out.append(ReferenceStep(code, *step, scene.established.copy(), scene.before_at_roll_m.copy()))
                time_s += round(every_s / interval) * interval
    return out


def _strings(values: Sequence[str | None]) -> np.ndarray:
    return np.asarray(["" if v is None else v for v in values], dtype=np.str_)


#: Where a census (`experiments.post_windows`) writes its edge-feature reference, below its directory (D104); named
#: by its version, so that a census holds the reference of each version written for it.
EDGES_REFERENCE = Path("conformance") / "edges_v3.npz"


def census_edges(census: str | Path) -> Path:
    """The edge-feature reference of the census in ``census`` (`EDGES_REFERENCE`): the one place its path is made."""
    return Path(census) / EDGES_REFERENCE


def _scene(step: ReferenceStep, geometry: AirportGeometry, separation, step_s: float):
    return traffic_of(joined(step.own, step.others), geometry, separation, step_s, established=step.established,
                      before_at_roll_m=step.releases)


def write_edge_reference(path: Path, steps: Sequence[ReferenceStep], geometries: Mapping[str, AirportGeometry],
                         step_s: float, judge: str) -> None:
    """The reference at ``path`` (new): ``steps``, the geometry of their airports (so that the check reads fixed inputs,
    whatever artefact is at hand), the windows' judge contract ``judge`` and their tokens by this code."""
    if path.exists():
        raise FileExistsError(f"{path} exists; a reference is written once")
    if not steps:
        raise ValueError("a reference of no step checks nothing")
    contract = judge_contract(judge)
    separations = {code: airport_separation(g) for code, g in geometries.items()}
    expected = [tokens(s.own, s.others, geometries[s.airport], separations[s.airport],
                       _scene(s, geometries[s.airport], separations[s.airport], step_s), contract, step_s)
                for s in steps]
    sizes = np.array([len(s.others) for s in steps], dtype=np.int64)

    def stacked(name: str) -> np.ndarray:
        return np.concatenate([getattr(s.others, name) for s in steps])

    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    airports = sorted({s.airport for s in steps})
    np.savez_compressed(
        buffer, schema=np.array(EDGES_REFERENCE_SCHEMA), edges_schema=np.array(EDGES_SCHEMA),
        features=np.asarray(TOKEN_FEATURES, dtype=np.str_), step_s=np.array(step_s), judge=np.array(judge),
        geometries=np.array(json.dumps({code: geometries[code].to_dict() for code in airports})),
        airport=np.asarray([s.airport for s in steps], dtype=np.str_),
        offsets=np.concatenate(([0], np.cumsum(sizes))).astype(np.int64),
        own_at=np.concatenate([s.own.at for s in steps]), own_before=np.concatenate([s.own.before for s in steps]),
        own_known=np.concatenate([s.own.known for s in steps]),
        own_runway=np.concatenate([s.own.runway_index for s in steps]),
        own_category=_strings([s.own.category[0] for s in steps]),
        own_established=np.array([s.established[0] for s in steps], dtype=bool),
        at=stacked("at"), before=stacked("before"), known=stacked("known"), runway=stacked("runway_index"),
        category=_strings([c for s in steps for c in s.others.category]),
        kind=_strings([c for s in steps for c in s.others.kind]),
        departure_runway=_strings([c for s in steps for c in s.others.departure_runway]),
        since_liftoff_s=stacked("since_liftoff_s"), departure_turn_deg=stacked("departure_turn_deg"),
        established=np.concatenate([s.established[1:] for s in steps]).astype(bool),
        release_offsets=np.concatenate(([0], np.cumsum((sizes + 1) ** 2))).astype(np.int64),
        releases=np.concatenate([s.releases.ravel() for s in steps]),
        tokens=np.concatenate(expected) if sizes.sum() else np.zeros((0, len(TOKEN_FEATURES)), dtype=np.float32))
    write_bytes_atomic(path, buffer.getvalue())


def _aircraft(at, before, known, runway, category, kind, departure_runway, since_liftoff_s, departure_turn_deg
              ) -> AircraftAt:
    count = len(known)
    return AircraftAt(keys=tuple(str(k) for k in range(count)), at=np.asarray(at, dtype=np.float64).reshape(-1, 3),
                      before=np.asarray(before, dtype=np.float64).reshape(-1, 3), known=np.asarray(known, dtype=bool),
                      runway_index=np.asarray(runway, dtype=np.int64),
                      category=tuple(None if c == "" else str(c) for c in category),
                      last_step=np.zeros(count, dtype=bool), go_around=np.zeros(count, dtype=bool),
                      departure_runway=tuple(None if c == "" else str(c) for c in departure_runway),
                      since_liftoff_s=np.asarray(since_liftoff_s, dtype=np.float64),
                      kind=tuple(str(c) for c in kind),
                      departure_turn_deg=np.asarray(departure_turn_deg, dtype=np.float64).reshape(-1, 2))


def require_conforming_edges(path: Path) -> Checked:
    """Compute the tokens of the reference at ``path`` again with the code on disk, on the reference's own inputs,
    geometry and judge contract; refused unless the reference is of this schema and of these features and every token
    is finite and within `TOLERANCE` of its reference."""
    with np.load(path) as arrays:
        data = {name: arrays[name] for name in arrays.files}
    if set(data) != _FIELDS or str(data["schema"]) != EDGES_REFERENCE_SCHEMA:
        raise ValueError(f"{path} is not a {EDGES_REFERENCE_SCHEMA} file")
    if str(data["edges_schema"]) != EDGES_SCHEMA or tuple(data["features"].tolist()) != TOKEN_FEATURES:
        raise ValueError(f"{path} holds the tokens of {str(data['edges_schema'])}, not {EDGES_SCHEMA}")
    geometries = {code: AirportGeometry.from_dict(g) for code, g in json.loads(str(data["geometries"])).items()}
    separations = {code: airport_separation(g) for code, g in geometries.items()}
    contract = judge_contract(str(data["judge"]))
    step_s, offsets, release_offsets = float(data["step_s"]), data["offsets"], data["release_offsets"]
    worst = 0.0
    for s, code in enumerate(data["airport"].tolist()):
        rows = slice(int(offsets[s]), int(offsets[s + 1]))
        own = _aircraft(data["own_at"][s], data["own_before"][s], data["own_known"][s:s + 1],
                        data["own_runway"][s:s + 1], data["own_category"][s:s + 1], [ARRIVAL], [""], [np.nan],
                        np.full((1, 2), np.nan))
        others = _aircraft(data["at"][rows], data["before"][rows], data["known"][rows], data["runway"][rows],
                           data["category"][rows], data["kind"][rows], data["departure_runway"][rows],
                           data["since_liftoff_s"][rows], data["departure_turn_deg"][rows])
        count = len(others) + 1
        step = ReferenceStep(code, own, others,
                             np.concatenate((data["own_established"][s:s + 1], data["established"][rows])),
                             data["releases"][int(release_offsets[s]):int(release_offsets[s + 1])].reshape(count, count))
        got = tokens(own, others, geometries[code], separations[code],
                     _scene(step, geometries[code], separations[code], step_s), contract, step_s)
        if len(got):
            difference = np.abs(got.astype(np.float64) - data["tokens"][rows].astype(np.float64))
            if not np.isfinite(difference).all():
                raise ValueError(f"the edge features or their reference {path} are not finite at step {s}: the code "
                                 "that computes them does not conform")
            worst = max(worst, float(difference.max()))
    if worst > TOLERANCE:
        raise ValueError(f"the edge features differ from their reference {path} by up to {worst:.3g} "
                         f"(tolerance {TOLERANCE:g}): the code that computes them does not conform")
    return Checked(steps=len(data["airport"]), tokens=int(offsets[-1]), max_difference=worst)
