"""The layout of a record batch on disk: file suffixes, the reference store, the roster row.

The records themselves (their shape, precision and kinds) are the evaluation package's write side,
:mod:`evaluation.record_writer`; this module holds what the optimizer batch and the learned model's export lay out
around them — the filename suffixes, the shared reference and observed-track store, the reference cache's schema and
integrity hash, and the ``summary.json`` roster row. Casadi-free, so the torch env imports it.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

# Record-filename contract — the single source for every writer and glob (the optimizer's
# `scenario_batch.py` AND the learning lane's record writers; this module is
# casadi-free, which is what lets the torch env import it).
# NOTE: ``*_reference_eval.json`` also matches the ``*_eval.json`` glob — reference
# records survive the stale-record sweeps only because they live under REFERENCES_DIR
# and those globs are non-recursive. (simulation/judge/records.py's CLI default pattern
# mirrors EVAL_SUFFIX but is owned by that package's public interface.)
STATES_SUFFIX = "_states.json"
EVAL_SUFFIX = "_eval.json"
REFERENCE_EVAL_SUFFIX = "_reference_eval.json"
REFERENCES_DIR = "references"
# One observed track, shared by every reference record that quotes it. The fitted-ADS-B and
# runway-threshold datasets reference the SAME flights and differ only in `target_state`, so
# writing the track twice duplicated ~67 KB per flight per dataset for a ~200-byte
# difference. The record keeps its own identity and boundary states and points at the track
# through the contract's existing `states_ref` indirection (`judge.records.load_record`
# resolves it), so nothing downstream reads a reference differently.
OBSERVED_TRACKS_DIR = "observed_tracks"
OBSERVED_TRACK_SUFFIX = "_track.json"

# The reference cache contract, beside the store layout it names (this module is the
# casadi-free single source both the optimizer batch and the pipeline runner import — the
# runner used to restate it as a comment-pinned mirror). v3 replaced each record's inline
# state array with a `states_ref` into the shared observed-track store above, so a v2
# manifest no longer describes what is on disk and must not be reused.
REFERENCE_CACHE_SCHEMA = "optimization-references-v3-shared-tracks"


def file_sha256(path: str | Path) -> str:
    """SHA-256 of a file's bytes — the integrity primitive of the reference cache."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def observed_track_path(reference_path: Path) -> Path:
    """The shared track file a reference record quotes, from the record's own path.

    The store is a SIBLING of the per-target reference directories (see
    ``OBSERVED_TRACKS_DIR``), so the mapping is pure path arithmetic — shared by the
    writer (the optimizer batch) and every validator of the cache contract.
    """
    stem = reference_path.name.removesuffix(REFERENCE_EVAL_SUFFIX)
    return reference_path.parent.parent / OBSERVED_TRACKS_DIR / (
        stem + OBSERVED_TRACK_SUFFIX
    )


# The roster row's identity, read off the scenario's source. REQUIRED: every scenario a writer
# rosters names its flight (id is the callsign and repeats daily, so the landing time is part of
# WHICH flight) and its target; a missing or null one is refused, never written as null.
# OPTIONAL: present only when the flight has it -- a row never carries an explicit null for it
# (a reader's ``row.get(key, default)`` would read that null, not the default).
ROW_REQUIRED_SOURCE_FIELDS = ("id", "icao24", "landing_time_utc", "arr_airport", "runway", "target_source")
ROW_OPTIONAL_SOURCE_FIELDS = ("callsign",)


def summary_row(
    source: dict[str, Any],
    *,
    status: str,
    states_file: str | None,
    eval_file: str | None,
    final_time_s: float | None,
    reason: str | None,
) -> dict[str, Any]:
    """One ``summary.json`` roster row: the flight's identity + outcome.

    The manifest-only read side (``simulation/judge/records.py`` resolves ``results[].eval_file``)
    and the batch metrics group on these fields, so the row shape lives here — beside the
    batch layout — and both writers (the optimizer batch and ``ts_transformer``) build
    their rows through it. Writers may add columns on top; they must not rename these.
    """
    missing = [name for name in ROW_REQUIRED_SOURCE_FIELDS if source.get(name) is None]
    if missing:
        raise ValueError(f"flight {source.get('id')!r}: a summary row needs source {missing}")
    return {
        **{name: source[name] for name in ROW_REQUIRED_SOURCE_FIELDS},
        **{name: source[name] for name in ROW_OPTIONAL_SOURCE_FIELDS if source.get(name) is not None},
        "status": status,
        "states_file": states_file,
        "eval_file": eval_file,
        "final_time_s": final_time_s,
        "reason": reason,
    }
