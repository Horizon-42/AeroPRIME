"""The test days are read once for each model (the user, 2026-11-07: the paper's comparison is read on the test days).

A reader of a test artefact's split (`labeller.artefact.TEST_OPENING`) claims the read before it reads: one file a
model and reader in the ledger beside the test artefact's SOURCE, ``<source>.test_reads/<reader>_<model sha256>.json``
(every test artefact opened from one source shares it: a model is read once, however often the test days are built),
created whole (exclusive) and naming the test artefact, the output and the options that decide the read. An artefact
that is not a test artefact is refused before anything is written. Once the readout is written the claim is
marked spent (`spend_test_read`); a spent claim refuses every later read of that model by that reader. A claim not
spent (a run that stopped before it wrote) is run again only to its own output with its own options: the rerun is the
same read. Nothing is chosen on the test days: the ledger is how the paper shows it. A held-out airport's test artefact
(`artefact.HELD_OUT`) holds other flights than its source's test days: its ledger is the airport's,
``<source>.<airport>.test_reads/`` — a model is read once on the test days and once on the held-out airport.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from labeller.artefact import held_out_airport, opened_from
from io_utils import file_sha256, utc_now, write_json_atomic
from data_roots import repo_relative

#: The ledger directory's suffix beside the test artefact's source.
LEDGER_SUFFIX = ".test_reads"


def ledger_of(test_artefact: Path) -> Path:
    """The ledger of the test artefact ``test_artefact`` (module docstring); refused for any other artefact."""
    source = opened_from(test_artefact)
    if source is None:
        raise ValueError(f"{test_artefact} is not a test artefact: the test days are read only from one")
    airport = held_out_airport(test_artefact)
    return source.with_name(source.name + ("" if airport is None else f".{airport}") + LEDGER_SUFFIX)


def claim_test_read(test_artefact: Path, model_file: Path, reader: str, out: Path, options: Mapping[str, Any]) -> Path:
    """The claim of ``reader``'s test read of the model in ``model_file`` into ``out`` (module docstring); its path."""
    ledger = ledger_of(test_artefact)
    ledger.mkdir(exist_ok=True)
    sha = file_sha256(model_file)
    path = ledger / f"{reader}_{sha}.json"
    record = {"reader": reader, "model": repo_relative(model_file), "model_sha256": sha,
              "test_artefact": repo_relative(test_artefact), "out": repo_relative(out),
              "options": json.loads(json.dumps(dict(options))), "utc": utc_now()}
    written = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    written.write_text(json.dumps(record), encoding="utf-8")
    try:
        os.link(written, path)                     # whole, or not at all
        return path
    except FileExistsError:
        old = json.loads(path.read_text(encoding="utf-8"))
    finally:
        written.unlink()
    if "spent_utc" in old:
        raise ValueError(f"{model_file} was read on the test days by {reader} already ({old['out']}); once a model")
    if any(old[key] != record[key] for key in ("test_artefact", "out", "options")):
        raise ValueError(f"{model_file}: {reader}'s test read is claimed for {old['out']} of {old['test_artefact']} "
                         f"with {old['options']}; a rerun is the same read")
    return path


def spend_test_read(claim: Path) -> None:
    """Mark the claim spent, once its readout is written."""
    record = json.loads(claim.read_text(encoding="utf-8"))
    write_json_atomic(claim, {**record, "spent_utc": utc_now()})
