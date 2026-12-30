"""arc ADE, arc FDE and the end against the landing gate of a written readout's flown tracks (`campaign.track_end`).

Reads one written readout and writes into ``--out`` (new): ``config.json`` (with ``not_recorded``: the flights of a
baseline readout that it did not record, so not read), ``rows.jsonl`` (one row for each flown
track: its flight, sample, side of the prior's selection, airport, stratum, outcome, arc ADE, arc FDE, the end's three
components and its distance to the gate, the errors over the first 2 min, ``h2min_*``) and ``summary.json`` (`summary`). The readout is not changed; nothing is
flown or judged again.

- a stage B free-generation readout (`prior_free_generation`, its ``sentences.npz``): each sentence's states from the
  first predicted step to its end. A val readout is read only when the prior's written claim of its val read names it
  (D85), as `prior_wind_regrade` reads it.
- a baseline rollout readout (`baseline_evaluate`, or `optimizer_evaluate` in the same format; its ``records/``): each recorded flight's predicted states, the
  airport frame by the airport's chart.

The observed track is the instruction artefact's signals from the start row to the end of the arrival slice. The gate is
the one of the runway in force at the end of the track (the user, 2026-11-07: the runway it actually lands on), the
runway the judge reads a landing on: a free-generation sentence's last runway word (the prior chooses its runway), a
baseline's observed landed runway (the judge's R on every row). An approach crossing (landed, landing_failed) of another
runway than that is refused. A row also carries the flight's observed landed runway (``observed_runway``) and the runway
of a crossing outcome (``crossed_runway``). The flown track's start must be the observed row (within 1 m). Every
distance is measured on the ground: the errors against the observed track from both tracks' geodetic positions, the
end against the gate on the plane tangent to the ellipsoid at the gate's threshold (`campaign.track_end`).

    python learning/run_ts.py track_end_readout --readout <a free-generation or baseline rollout directory> --out <a new directory>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from judge.landing import LANDED
from ts_transformer.campaign.baseline_judge import OPTIMIZER_READOUT_SCHEMA
from ts_transformer.campaign.baseline_judge import READOUT_SCHEMA as BASELINE_SCHEMA
from ts_transformer.campaign.free_generation import FREE_GENERATION_SCHEMA, read_sentences
from ts_transformer.campaign.track_end import (
    HORIZON_FIELDS, arc_errors, at_threshold, gate_offsets, gate_runway, horizon_errors, runway_in_force,
)
from ts_transformer.geometry.ground import chart_geodetic
from labeller.artefact import closed_loop_sentences, load_candidates, load_signals, load_spec
from labeller.faults import faulty_flights
from io_utils import utc_now, write_json_atomic
from ts_transformer.prior import training_files as files
from ts_transformer.prior.checkpoint import holds_written_claim, written_claim
from ts_transformer.prior.selection import side
from ts_transformer.repo_layout import REPO_ROOT, git_state, repo_relative, this_checkout

#: v5 (2026-11-08): no common plane: the errors against the observed track from geodetic positions (3D in
#: earth-centred coordinates, horizontal on the ellipsoid, east/north at the observed point), the gate's components on
#: the threshold's tangent plane; v4 (2026-11-08): every distance on the ground, the tracks on the plane tangent at the gate's threshold (v1–v3 read
#: the airport frame's chart metres); v3 (2026-11-07): the errors over the first 2 min; v2: the gate of the runway in
#: force at the end; v1 read the observed landed runway's.
SCHEMA = "ts-track-end-readout-v5"
#: The fixed horizon of `horizon_errors` (the user, 2026-11-07: the papers' 2 min), and the 2 s rows in it.
HORIZON_S = 120.0
ROW_S = 2.0
HORIZON_ROWS = round(HORIZON_S / ROW_S)
#: A row's names of the horizon errors.
HORIZON_KEYS = tuple(f"h2min_{name}" for name in HORIZON_FIELDS)
#: The flown track's start and the observed row it starts on agree within this (m).
START_TOLERANCE_M = 1.0
COMPONENTS = ("before_threshold_m", "right_of_course_m", "above_gate_centre_m")


def observed_from(signal, row: int) -> np.ndarray:
    """The observed track ``[N, 3]`` (east, north, height MSL) from the signals' 2 s row ``row`` to their end."""
    return np.column_stack([signal.e_m, signal.n_m, signal.altitude_m])[row:]


def free_generation_tracks(readout_dir: Path, sentences: Sequence[Any],
                           ) -> Iterator[tuple[dict[str, Any], int, np.ndarray]]:
    """``(row fields, observed start row, flown [N, 3])`` of each sentence of a free-generation readout (``sentences``:
    the closed-loop sentences of its split and row interval)."""
    _, stored = read_sentences(readout_dir)
    for item in stored:
        rows = sentences[item.index].rows
        prefix = int(np.flatnonzero(rows.on_interval)[rows.start])
        yield ({"index": item.index, "sample": item.sample, "outcome": item.row["outcome"],
                "crossing": item.row["crossing"], "runway_index": runway_in_force(item.words)},
               rows.first_row + prefix, item.states[prefix:, :3])


def baseline_tracks(readout_dir: Path, recorded: Sequence[dict[str, Any]], sentences: Sequence[Any],
                    geometries: dict[str, Any]) -> Iterator[tuple[dict[str, Any], int, np.ndarray]]:
    """``(row fields, observed start row, flown [N, 3])`` of each of the ``recorded`` flights (rows of
    ``rows.jsonl``) of a baseline rollout readout; the runway in force its observed landed runway (``sentences``)."""
    for row in recorded:
        stored = json.loads((readout_dir / "records" / f"{row['flight_key']}_states.json").read_text(encoding="utf-8"))
        states = stored["predicted_states"]
        lat, lon = (np.array([s[key] for s in states]) for key in ("lat", "lon"))
        east, north = geometries[row["airport"]].frame.horizontal_from_latlon(lat, lon)
        yield ({"index": row["index"], "sample": 0, "outcome": row["outcome"], "crossing": row["crossing"],
                "runway_index": sentences[row["index"]].withheld.runway_index},
               int(stored["source"]["anchorIndex"]),
               np.column_stack([east, north, [s["alt"] for s in states]]))


def _stats(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    a = np.asarray(values, dtype=np.float64)
    return {"mean": float(a.mean()), "median": float(np.median(a)), "p5": float(np.percentile(a, 5)),
            "p95": float(np.percentile(a, 95))}


def block(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """The tracks, the landed share, the tracks landed on a runway other than the observed one, and the statistics of
    each metric over all tracks; the gate distance also over the tracks that did not land."""
    landed = sum(r["outcome"] == LANDED for r in rows)
    elsewhere = sum(r["outcome"] == LANDED and r["crossed_runway"] != r["observed_runway"] for r in rows)
    not_landed = [r for r in rows if r["outcome"] != LANDED]
    return {"tracks": len(rows), "landed": landed, "landed_share": landed / len(rows),
            "landed_on_another_runway": elsewhere,
            "outcomes": {o: sum(r["outcome"] == o for r in rows) for o in sorted({r["outcome"] for r in rows})},
            **{key: _stats([r[key] for r in rows]) for key in ("arc_ade_m", "arc_fde_m", "gate_distance_m", *COMPONENTS)},
            "h2min": {"tracks": sum(r[HORIZON_KEYS[0]] is not None for r in rows),
                      **{key: _stats([r[key] for r in rows if r[key] is not None]) for key in HORIZON_KEYS}},
            "gate_distance_not_landed_m": {"tracks": len(not_landed),
                                           **(_stats([r["gate_distance_m"] for r in not_landed]) or {})}}


def summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """By side of the prior's selection ("all" too): by airport and stratum ("all" for each), and by outcome."""
    out = {}
    for side_name in ("all", *sorted({r["side"] for r in rows})):
        members = [r for r in rows if side_name == "all" or r["side"] == side_name]
        cells: dict[str, Any] = {}
        for airport in ("all", *sorted({r["airport"] for r in members})):
            here = [r for r in members if airport == "all" or r["airport"] == airport]
            cells[airport] = {stratum: block([r for r in here if stratum == "all" or r["stratum"] == stratum])
                              for stratum in ("all", *sorted({r["stratum"] for r in here}))}
        cells["by_outcome"] = {o: block([r for r in members if r["outcome"] == o])
                               for o in sorted({r["outcome"] for r in members})}
        out[side_name] = cells
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--readout", type=Path, required=True,
                        help="a prior_free_generation, baseline_evaluate or optimizer_evaluate directory")
    parser.add_argument("--out", type=Path, required=True, help="a new directory")
    parser.add_argument("--smoke", action="store_true", help="SMOKE: allowed from a tree with changes; recorded")
    args = parser.parse_args(argv)
    readout_dir, out = (p if p.is_absolute() else REPO_ROOT / p for p in (args.readout, args.out))
    if out.exists():
        parser.error(f"{out} exists; a readout is written once, into a new directory")
    git = git_state()
    if git["dirty"] and not args.smoke:
        parser.error("the tree has uncommitted changes; a readout is run from a commit")
    config = json.loads((readout_dir / "config.json").read_text(encoding="utf-8"))
    if config["smoke"] and not args.smoke:
        parser.error(f"{readout_dir} is a smoke readout: only a --smoke readout is made from it")
    instructions = Path(this_checkout(config["instructions"]))
    split, selection = config["split"], config["selection"]
    if config["schema"] == FREE_GENERATION_SCHEMA:
        prior_dir = Path(this_checkout(config["prior"]))
        if split == "val" and not holds_written_claim(prior_dir, files.CLAIM_READER, readout_dir):
            raise SystemExit(f"{readout_dir}: a readout of the val days that {prior_dir}'s written claim of its val "
                             f"read does not name ({written_claim(prior_dir, files.CLAIM_READER)}) (D85)")
    elif config["schema"] not in (BASELINE_SCHEMA, OPTIMIZER_READOUT_SCHEMA):
        parser.error(f"{readout_dir} is none of {FREE_GENERATION_SCHEMA}, {BASELINE_SCHEMA}, {OPTIMIZER_READOUT_SCHEMA}")

    geometries = load_candidates(instructions)
    signals = load_signals(instructions, split)
    sentences = closed_loop_sentences(instructions, split, float(config["row_interval_s"]), load_spec(instructions))
    faulty = faulty_flights(instructions, split)
    if config["schema"] == FREE_GENERATION_SCHEMA:
        kind, not_recorded, tracks = "free_generation", 0, free_generation_tracks(readout_dir, sentences)
    else:
        flights = [json.loads(line) for line in (readout_dir / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
        recorded = [row for row in flights if row["recorded"]]
        kind, not_recorded = "baseline", len(flights) - len(recorded)
        tracks = baseline_tracks(readout_dir, recorded, sentences, geometries)
    rows = []
    for fields, start_row, flown in tracks:
        i, crossing, runway = fields["index"], fields.pop("crossing"), fields.pop("runway_index")
        signal, withheld = signals[i], sentences[i].withheld
        observed = observed_from(signal, start_row)
        if np.linalg.norm(flown[0] - observed[0]) > START_TOLERANCE_M:
            raise ValueError(f"{readout_dir}: flight {i} sample {fields['sample']} does not start on its observed row "
                             f"{start_row} ({flown[0]} against {observed[0]})")
        airport = geometries[signal.airport]
        candidate = airport.candidates[gate_runway(fields["outcome"], crossing, runway)]
        flown_geodetic, observed_geodetic = (chart_geodetic(airport.frame, track) for track in (flown, observed))
        rows.append({**fields, "dataset_id": signal.dataset_id, "airport": signal.airport, "stratum": withheld.stratum,
                     "side": side(selection, withheld.outcome, i in faulty), "runway": candidate.ident,
                     "observed_runway": airport.candidates[withheld.runway_index].ident,
                     "crossed_runway": None if crossing is None else airport.candidates[crossing["runway_index"]].ident,
                     **arc_errors(flown_geodetic, observed_geodetic),
                     **gate_offsets(at_threshold(airport.frame, flown, candidate), candidate),
                     **{f"h2min_{k}": v
                        for k, v in horizon_errors(flown_geodetic, observed_geodetic, HORIZON_ROWS).items()}})

    out.mkdir(parents=True)
    write_json_atomic(out / "config.json", {
        "schema": SCHEMA, "written_utc": utc_now(), "readout": repo_relative(readout_dir), "kind": kind,
        "instructions": repo_relative(instructions), "split": split, "selection": selection, "git": git,
        "smoke": args.smoke, "not_recorded": not_recorded,
        "rule": "every distance on the ground, from geodetic positions (WGS84), heights MSL: a 3D distance between "
                "earth-centred positions, a horizontal one on the ellipsoid, east/north in the local frame at the "
                "observed point; the end against the gate on the plane tangent to the ellipsoid at the gate's "
                "threshold. arc ADE: the mean 3D distance at the fractions 1/64..1 of each path's own horizontal arc "
                "length; arc "
                "FDE: between the two last points; the observed path from the start row to the end of the arrival "
                "slice. The end: the last row, or the point on the threshold plane of the runway in force at the end "
                "(a sentence's last runway word; a baseline's observed landed runway) "
                "where the last step crosses it; before the threshold along the course, right of the centreline, "
                "above LTP + TCH; the gate the evaluation's (the runway's half-width, +-22 m about LTP + TCH), the "
                "distance 0 inside it. h2min: time-aligned over the first 60 2 s rows after the start, the mean "
                "absolute error in east, north and height, the ADE and the FDE at 120 s; none for a track or an "
                "observed track shorter than 120 s (h2min.tracks counts the tracks with a value)"})
    with open(out / "rows.jsonl", "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    result = summary(rows)
    write_json_atomic(out / "summary.json", result)
    head = result["all"]["all"]["all"]
    print(json.dumps({"out": str(out), "tracks": len(rows), "not_recorded": not_recorded, **{
        key: head[key]["median"] for key in ("arc_ade_m", "arc_fde_m", "gate_distance_m")}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
