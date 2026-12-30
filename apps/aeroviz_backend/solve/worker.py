"""The worker process of one model line (`engine.Line`): it reads one JSON request a line on stdin and writes one JSON
answer a line on stdout.

The first line it writes is ``{"ready": true, ...}`` once the line is open, or ``{"ready": false, "error": ...}``.
A request is ``{"op": "scenes", "airport", "spanS"}``, ``{"op": "scene", "anchor", "spanS"}``, ``{"op": "solve",
"mode", "anchor", "spanS", "model", "controlled", "edits", "seed", "windOn"}`` or ``{"op": "optimizerScene", "mode", "anchor",
"spanS", "controlled", "edits"}`` (the edited scene as the optimizer flies it, `engine.Line.optimizer_scene`). An answer is ``{"ok": true, "answer": ...}``, or
``{"ok": false, "refused": bool, "error": ...}`` (refused: a request the engine refuses by name, a 400).

Library output goes to stderr: the protocol owns stdout. The process runs at low priority, one torch thread, beside the
campaigns (`docs/apps/frontend/38-solve-view.md` C5).

    ./py -m aeroviz_backend.solve.worker --line <id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from typing import Any, TextIO

from aeroviz_backend.solve.registry import read_registry

#: The scenes of which the worker keeps the aircraft's starts (a free edit is read against its aircraft's start).
KEPT_SCENES = 16


def field(request: dict[str, Any], name: str, kinds: type | tuple[type, ...]) -> Any:
    """A request's field, refused by name when it is missing or of another JSON type."""
    from aeroviz_backend.solve import engine

    if name not in request:
        raise engine.SolveRefused(f"the request has no field {name!r}")
    value = request[name]
    if not isinstance(value, kinds) or isinstance(value, bool):        # JSON true is no number
        raise engine.SolveRefused(f"the request's {name!r} is a {type(value).__name__}")
    return value


def answer_of(line: Any, request: dict[str, Any], starts: dict[tuple[str, float], dict[str, Any]]) -> Any:
    """The answer to one request (module docstring). Every field is read here: a request that lacks one, or gives one of
    another type, is refused by name; anything that fails later is the worker's failure."""
    from aeroviz_backend.solve import engine

    if not isinstance(request, dict):
        raise engine.SolveRefused("a request is a JSON object")
    op = field(request, "op", str)
    if op == "scenes":
        airport, span = field(request, "airport", str), float(field(request, "spanS", (int, float)))
        return {"airport": airport, "spanS": span, "scenes": line.scenes(airport, span)}
    if op == "scene":
        anchor, span = field(request, "anchor", str), float(field(request, "spanS", (int, float)))
        scene = line.scene(anchor, span)
        scene["reference"] = line.reference(scene["airport"])
        keep(starts, (anchor, span), scene)
        return scene
    if op in ("solve", "optimizerScene"):
        anchor, span = field(request, "anchor", str), float(field(request, "spanS", (int, float)))
        mode = field(request, "mode", str)
        controlled = field(request, "controlled", (str, type(None)))
        raw_edits = field(request, "edits", dict)
        if op == "solve":
            model, seed = field(request, "model", str), field(request, "seed", int)
            if "windOn" not in request:
                raise engine.SolveRefused("the request has no field 'windOn'")
            wind_on = request["windOn"]
            if not isinstance(wind_on, bool):                  # the page's wind switch
                raise engine.SolveRefused(f"the request's 'windOn' is a {type(wind_on).__name__}, not true or false")
        key = (anchor, span)
        if key not in starts:
            keep(starts, key, line.scene(anchor, span))
        scene = starts[key]
        geometry = line.context.geometries[scene["airport"]]
        candidates = [c.ident for c in geometry.candidates]
        by_key = {a["key"]: a for a in scene["aircraft"]}
        edits = {}
        for flight, raw in raw_edits.items():
            if flight not in by_key:
                raise engine.SolveRefused(f"{flight} is not an aircraft of the scene")
            edits[flight] = engine.edit_of(edit_fields(raw), by_key[flight]["start"], geometry, candidates)
        if op == "optimizerScene":
            return line.optimizer_scene(mode, anchor, span, edits, controlled=controlled)
        return line.solve(mode, anchor, span, model, edits, controlled=controlled, seed=seed, wind_on=wind_on)
    raise engine.SolveRefused(f"no operation {op!r}")


#: The fields of an edit of each kind (`engine.edit_of`), all numbers but ``runway`` (an ident or null).
EDIT_FIELDS = {"trained": ("turnDeg", "heightM", "speedScale"),
               "free": ("latDeg", "lonDeg", "headingDeg", "heightMslM", "speedMps")}


def edit_fields(raw: Any) -> dict[str, Any]:
    """An edit's fields, checked: its kind's numbers, ``entryShiftS``, ``runway``; no other field."""
    from aeroviz_backend.solve import engine

    if not isinstance(raw, dict):
        raise engine.SolveRefused("an edit is a JSON object")
    kind = field(raw, "kind", str)
    if kind not in EDIT_FIELDS:
        raise engine.SolveRefused(f"an edit is 'trained' or 'free', not {kind!r}")
    names = (*EDIT_FIELDS[kind], "entryShiftS")
    extra = set(raw) - {"kind", "runway", *names}
    if extra:
        raise engine.SolveRefused(f"a {kind} edit has no field {sorted(extra)}")
    out = {"kind": kind, "runway": field(raw, "runway", (str, type(None)))}
    out.update({name: float(field(raw, name, (int, float))) for name in names})
    return out


def keep(starts: dict[tuple[str, float], dict[str, Any]], key: tuple[str, float], scene: dict[str, Any]) -> None:
    """Keep a scene's aircraft and airport, the newest `KEPT_SCENES` scenes."""
    starts.pop(key, None)
    starts[key] = {"airport": scene["airport"], "aircraft": scene["aircraft"]}
    while len(starts) > KEPT_SCENES:
        starts.pop(next(iter(starts)))


def serve(line_id: str, out: TextIO) -> int:
    """Open the line, then answer requests until stdin closes."""
    import torch

    from aeroviz_backend.solve import engine

    torch.set_num_threads(1)
    entries = {e["id"]: e for e in read_registry()}
    if line_id not in entries:
        write(out, {"ready": False, "error": f"no model line {line_id!r} in the registry: {sorted(entries)}"})
        return 2
    try:
        line = engine.Line(entries[line_id])
    except Exception as exc:                              # the line cannot open: say why, then stop
        traceback.print_exc()
        write(out, {"ready": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1
    write(out, {"ready": True, "line": line.id, "label": line.label, "airports": line.airports})
    starts: dict[tuple[str, float], dict[str, Any]] = {}
    for raw in sys.stdin:
        try:
            write(out, {"ok": True, "answer": answer_of(line, json.loads(raw), starts)})
        except engine.SolveRefused as exc:
            write(out, {"ok": False, "refused": True, "error": str(exc)})
        except Exception as exc:                          # the worker's failure (an engine bug, bad JSON): a 500
            traceback.print_exc()
            write(out, {"ok": False, "refused": False, "error": f"{type(exc).__name__}: {exc}"})
    return 0


def write(out: TextIO, record: dict[str, Any]) -> None:
    out.write(json.dumps(record, allow_nan=False) + "\n")
    out.flush()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--line", required=True, help="a model line's id in the registry")
    args = parser.parse_args(argv)
    os.nice(10)
    out = os.fdopen(os.dup(sys.stdout.fileno()), "w", encoding="utf-8")
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())        # library prints go to stderr
    sys.stdout = sys.stderr
    return serve(args.line, out)


if __name__ == "__main__":
    raise SystemExit(main())
