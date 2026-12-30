"""``./py -m evaluation.windows.judged --tracks <dir>``: the window judge of every method (the user, 2026-11-16: every
producer writes the one format, `windows.tracks`; this program judges it, `windows.judge`).

It rebuilds the windows the tracks name (`windows.selection.selection_of`, with the procedure root they record) and their commanded aircraft
(`windows.flights.prepared`: the starts, the two-tier model's time limits, what the landing judge reads), refuses tracks
that do not hold each window's aircraft by name in the window's order, judges every window, and writes into
``<tracks>/judged`` (new): ``config.json`` (the tracks' config and this judge's commit); ``windows.jsonl`` (a line a
window, `judge.judged_line`); ``tracks.npz`` (each aircraft's judged positions ``[rows, 3]`` in the lines' order:
``positions`` and ``offsets``); ``summary.json`` (`judge.summed`). Nothing is flown or claimed: the read that wrote the
tracks claimed its test read. A test read is judged from a clean tree.

    ./py -m evaluation.windows.judged --tracks outputs/learning/POOLED/baselines/test_windows_v24_20261115/<read>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from evaluation.windows.flights import prepared
from evaluation.windows.judge import judged_line, summed
from evaluation.windows.selection import selection_of
from evaluation.windows.tracks import JUDGED_BY_THE_METHOD, read_tracks
from io_utils import utc_now, write_json_atomic
from ts_transformer.multi.separation import Answering
from ts_transformer.repo_layout import REPO_ROOT, git_state, this_checkout

#: The format of ``judged/config.json``.
JUDGED_SCHEMA = "window-tracks-judged-v1"
#: The judge's directory inside a tracks directory.
JUDGED = "judged"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--tracks", type=Path, required=True, help="a window tracks directory (windows.tracks)")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    absolute = lambda p: p if p.is_absolute() else REPO_ROOT / p                      # noqa: E731
    tracks_dir = absolute(args.tracks)
    out = tracks_dir / JUDGED
    if out.exists():
        raise SystemExit(f"{out} exists; a judgement is written once, into a new directory")
    config, given = read_tracks(tracks_dir)
    if config["method"] in JUDGED_BY_THE_METHOD:
        raise SystemExit(f"{tracks_dir}: the {config['method']} tracks were judged by the method as it flew them; each "
                         "aircraft's verdict is in its extra, the sums in readout.json")
    selection = selection_of(config["selection"])
    git = git_state()
    if git["dirty"] and selection.test:
        raise SystemExit("the tree has uncommitted changes; a test read is judged from a commit")
    if [w.place for w in given] != selection.places:
        raise SystemExit(f"{tracks_dir}: the tracks' {len(given)} windows are not the selection's "
                         f"{len(selection.places)} windows in its order")
    flights, landings, spec = prepared(selection, this_checkout(config["executor"]), this_checkout(config["metar_root"]))
    split = selection.split
    answering = Answering(split.separations, split.finals, spec.step_s)
    lines, positions = [], []
    for done, (flight, landing, window) in enumerate(zip(flights, landings, given), 1):
        code = flight.window.scene.geometry.code
        line, judged_tracks = judged_line(flight, landing, window, answering, split.separations[code],
                                          split.finals[code], spec, config["crossing_wind"])
        lines.append(line)
        positions.extend(judged_tracks)
        if done % 100 == 0 or done == len(flights):
            print(f"windows judged: {done}/{len(flights)}", flush=True)
    out.mkdir()
    write_json_atomic(out / "config.json", {"schema": JUDGED_SCHEMA, "written_utc": utc_now(), "tracks": config,
                                            "git": git})
    lengths = [len(t) for t in positions]
    np.savez_compressed(out / "tracks.npz", positions=np.concatenate(positions).astype(np.float32),
                        offsets=np.concatenate(([0], np.cumsum(lengths))).astype(np.int64))
    with open(out / "windows.jsonl", "w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line) + "\n")
    summary = summed(lines)
    write_json_atomic(out / "summary.json", summary)
    cell = summary["all"]["all"]["all"]
    print(json.dumps({"out": str(out), "windows": cell["windows"], "aircraft": cell["aircraft"],
                      "landed_share": cell["landed_share"], "lost_separation_share": cell["lost_separation_share"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
