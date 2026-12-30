"""The executor spec on disk: the parameters, with a sha, written once — the vocabulary's rule for its own spec.

``spec.json`` carries the parameters (`ExecutorParams`), their sha, the vocabulary spec they were derived from and the
git state; ``measurements.json`` where every value comes from. Nothing here is ever overwritten.

THE EXECUTOR IS CHECKED BY WHAT IT FLIES, NEVER BY ITS SOURCE:
beside the spec, ``conformance/`` holds its reference tracks — labelled flights flown by the code that wrote the spec, in
the same run — and the check flies them again, in every way the executor flies
(`autopilot.conformance.require_conforming_executor`, through `replay.open_executor`), in the tests, by the
`conformance` runner and at a campaign's start; a reader opens the spec with `replay.open_spec`. There is no passed
record and no
digest of code: a code change whose tracks stay within the bounds opens everything, and one that moves a track is
refused by name where it is used.

Design: vocabulary.md §7.2 (D38, D57, D58, D73, D77, D79, D81, D84).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from executor.params import FORMAL_START_RULES, LATER_SETTINGS, ExecutorParams
from io_utils import write_json_atomic

#: The format of ``spec.json``. Its parameters are those of the first-principles executor: a first-order-lag plant with
#: an exact inverse that reads the plant's actuators (the three time constants), the roll rate p and the start rule; no
#: path-rate parameter, no word-clock parameter, no parameter of the decision-altitude check, and no digest of the
#: executor's or the labeller's code. The laws read the vocabulary's leads; a level word is flown at T + E MSL, E the
#: airport elevation; the flight ends where the judge ends it; the bank's limits hold from the first cycle; the frame
#: has its origin at the airport reference; the speed law flies only speed words; v13: the altitude law flies the
#: altitude targets (step targets, one model of the reach, no angle words and no go-around angle; handover
#: notes/two_tier4_offset_stage_b_handover.zh.md §2.2); v14: a level class's target is captured, levelled off from the
#: capture acceleration ``capture_accel_mps2`` (a required parameter; the same handover §2.2, the user 2026-12-06).
EXECUTOR_SPEC_SCHEMA = "ts-executor-spec-v14"


def params_to_dict(params: ExecutorParams) -> dict[str, Any]:
    """The params as a spec holds them: a later setting (`params.LATER_SETTINGS`) at its default is left out,
    so a spec written before it keeps its bytes and its sha."""
    return {name: value for name, value in asdict(params).items()
            if not (name in LATER_SETTINGS and value == LATER_SETTINGS[name])}


def params_from_dict(data: dict[str, Any]) -> ExecutorParams:
    """A spec's params: every field required but the later settings, which read as their defaults when absent."""
    names = {field.name for field in fields(ExecutorParams)}
    required = names - set(LATER_SETTINGS)
    if not required <= set(data) <= names:
        raise ValueError(f"an executor spec needs {sorted(required)} and may hold {sorted(LATER_SETTINGS)}; missing "
                         f"{sorted(required - set(data))}, extra {sorted(set(data) - names)}")
    return ExecutorParams(**data)


def params_sha256(params: ExecutorParams) -> str:
    canonical = json.dumps(params_to_dict(params), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()



def _fresh(path: Path) -> Path:
    if path.exists():
        raise FileExistsError(f"{path} exists; an executor spec is never overwritten")
    return path


def write_spec(directory: Path, params: ExecutorParams, vocabulary_sha256: str, measurements: dict[str, Any],
               source: dict[str, Any]) -> None:
    if params.start_rule not in FORMAL_START_RULES:
        raise ValueError(f"start rule {params.start_rule!r} is none of {FORMAL_START_RULES}: no spec holds another (D77)")
    directory.mkdir(parents=True, exist_ok=True)
    sha = params_sha256(params)
    write_json_atomic(_fresh(directory / "spec.json"), {
        "schema": EXECUTOR_SPEC_SCHEMA, "sha256": sha, "params": params_to_dict(params),
        "vocabulary_spec_sha256": vocabulary_sha256, "source": source})
    write_json_atomic(_fresh(directory / "measurements.json"), {"spec_sha256": sha, **measurements})


def load_spec(directory: Path) -> tuple[ExecutorParams, dict[str, Any]]:
    """The params and the whole record; refused unless the file is this format and its sha is its params'."""
    record = json.loads((directory / "spec.json").read_text(encoding="utf-8"))
    if record["schema"] != EXECUTOR_SPEC_SCHEMA:
        raise ValueError(f"{directory / 'spec.json'} is not a {EXECUTOR_SPEC_SCHEMA} file")
    params = params_from_dict(record["params"])
    if params_sha256(params) != record["sha256"]:
        raise ValueError(f"{directory / 'spec.json'}: the params do not hash to the recorded sha")
    if params.start_rule not in FORMAL_START_RULES:
        raise ValueError(f"{directory / 'spec.json'}: start rule {params.start_rule!r} is none of {FORMAL_START_RULES} "
                         f"(D77: the centred fit is A33's comparison only)")
    return params, record


#: Beside a spec: its reference tracks, written with it (`autopilot.conformance`).
CONFORMANCE_DIRECTORY = "conformance"
