"""The fingerprint of the arrival data a run was trained on (`arrival_data_provenance`; the instruction artefact
records it). Pure hashing over JSON — no torch, no numpy, no trajectory values.

**The identity of an eligibility roster is its eligible SET, never the roster file's
bytes.** The roster embeds UPSTREAM provenance (which observed evaluation report it was
joined against), so regenerating that report moves the file's bytes while the eligible set
stays identical — and a byte-bound identity then refused every checkpoint trained before
the regeneration on data that did not change (2026-09-07: observed reports v6 -> v9, five
airports, eligible sets byte-for-byte identical). Hence ``eligible_set_sha256``: the
recorded identity is a digest of the eligible flight keys.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from trajectory_data_process.harvest.arrivals import resolve_arrival_manifest


ARRIVAL_DATA_PROVENANCE_SCHEMA = "ts-arrival-data-v4-eligible-set"


def eligible_set_digest(keys: Iterable[str]) -> str:
    """The content identity of a set of flight identities: sorted, newline-joined, sha256.

    THE one definition: the provenance's ``eligible_set_sha256`` is it. A second implementation would be a second
    answer to "same data?".
    """
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


def manifest_paths(paths: str | Path | Sequence[str | Path]) -> list[Path]:
    """Resolve one or more manifests, rejecting duplicate airport inputs."""
    raw_paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not raw_paths:
        raise ValueError("at least one arrival manifest is required")

    resolved: list[tuple[str, Path]] = []
    seen_airports: set[str] = set()
    for raw_path in raw_paths:
        manifest_path = resolve_arrival_manifest(raw_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError(
                f"{manifest_path} is not an arrival manifest object; legacy flight-array "
                "inputs are no longer supported"
            )
        airport = str(manifest.get("airport") or "").strip().upper()
        if not airport:
            raise ValueError(f"{manifest_path} does not declare an airport")
        if airport in seen_airports:
            raise ValueError(f"multiple arrival manifests supplied for airport {airport}")
        seen_airports.add(airport)
        resolved.append((airport, manifest_path))
    return [path for _airport, path in sorted(resolved)]


def _roster_document(raw_roster: str | Path) -> tuple[Path, bytes, dict[str, Any]]:
    """One eligibility roster's path, bytes and parsed document."""
    roster_path = Path(raw_roster).resolve()
    roster_bytes = roster_path.read_bytes()
    roster = json.loads(roster_bytes)
    if not isinstance(roster, dict):
        raise ValueError(f"{roster_path} is not an eligibility roster object")
    if not str(roster.get("airport") or "").strip():
        raise ValueError(f"{roster_path} does not declare an airport")
    return roster_path, roster_bytes, roster


def _roster_eligible_keys(roster_path: Path, roster: dict[str, Any]) -> list[str]:
    """Validate one lateral-pass roster's policy and identities; return its eligible keys."""
    from ts_transformer.data.lateral_eligibility import (  # local import keeps the loader policy-agnostic
        LATERAL_PASS_POLICY,
        LATERAL_PASS_ROSTER_SCHEMA,
    )
    if roster.get("schema_version") != LATERAL_PASS_ROSTER_SCHEMA:
        raise ValueError(f"{roster_path} has the wrong eligibility schema")
    if roster.get("policy") != LATERAL_PASS_POLICY:
        raise ValueError(f"{roster_path} has the wrong eligibility policy")
    keys = roster.get("eligible_flight_keys")
    if (
        not isinstance(keys, list)
        or any(not isinstance(key, str) or not key for key in keys)
        or len(set(keys)) != len(keys)
    ):
        raise ValueError(f"{roster_path} has invalid eligible flight identities")
    return keys


def arrival_data_provenance(
    paths: str | Path | Sequence[str | Path],
    *,
    eligibility_rosters: Sequence[str | Path] | None = None,
) -> dict[str, Any]:
    """Fingerprint the exact canonical arrival rosters used by a training run.

    The manifest digest catches any roster, slice, target, or metadata change.  Keeping
    each flight's canonical source digest as well makes the checkpoint independently
    auditable without reopening every source track.
    """
    roster_by_airport: dict[str, tuple[Path, dict[str, Any]]] = {}
    for raw_roster in eligibility_rosters or ():
        roster_path, _roster_bytes, roster = _roster_document(raw_roster)
        airport = str(roster["airport"]).strip().upper()
        if airport in roster_by_airport:
            raise ValueError(f"multiple eligibility rosters supplied for airport {airport}")
        roster_by_airport[airport] = (roster_path, roster)

    manifest_entries: list[dict[str, Any]] = []
    manifest_airports: set[str] = set()
    for manifest_path in manifest_paths(paths):
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        records = manifest.get("records") if isinstance(manifest, dict) else None
        if not isinstance(records, list):
            raise ValueError(f"{manifest_path} lacks an arrival records roster")
        airport = str(manifest.get("airport") or "").strip().upper()
        manifest_airports.add(airport)

        eligible_keys: set[str] | None = None
        eligibility: dict[str, Any] | None = None
        if eligibility_rosters is not None:
            if airport not in roster_by_airport:
                raise ValueError(f"no eligibility roster supplied for airport {airport}")
            roster_path, roster = roster_by_airport[airport]
            sources = roster.get("sources")
            manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
            if (
                not isinstance(sources, dict)
                or sources.get("arrival_manifest_sha256") != manifest_digest
            ):
                raise ValueError(f"{roster_path} was built for a different arrival manifest")
            keys = _roster_eligible_keys(roster_path, roster)
            eligible_keys = set(keys)
            # No `counts`: three of the roster's five are REJECT tallies read off the
            # observed evaluation (`excluded_lateral_indeterminate`, `evaluation_only`),
            # so a re-graded flight that never was eligible would move them and refuse the
            # checkpoint — the same defect this schema exists to remove. The two that do
            # describe the eligible cohort are already recorded as
            # `arrival_candidate_count` and `source_records`.
            eligibility = {
                "schema_version": roster["schema_version"],
                "policy": roster["policy"],
                "eligible_set_sha256": eligible_set_digest(keys),
            }

        source_records: list[dict[str, str]] = []
        seen: set[str] = set()
        for index, row in enumerate(records):
            if not isinstance(row, dict):
                raise ValueError(f"{manifest_path}: arrival record {index} is not an object")
            key = row.get("flight_key")
            source_sha256 = row.get("source_sha256")
            if not isinstance(key, str) or not key:
                raise ValueError(f"{manifest_path}: arrival record {index} lacks flight_key")
            if key in seen:
                raise ValueError(f"{manifest_path} lists duplicate flight_key {key!r}")
            if (
                not isinstance(source_sha256, str)
                or len(source_sha256) != 64
                or any(char not in "0123456789abcdef" for char in source_sha256.lower())
            ):
                raise ValueError(
                    f"{manifest_path}: arrival record {index} has invalid source_sha256"
                )
            seen.add(key)
            if eligible_keys is not None and key not in eligible_keys:
                continue
            source_records.append(
                {"flight_key": key, "source_sha256": source_sha256.lower()}
            )

        source_records.sort(key=lambda item: item["flight_key"])
        if eligible_keys is not None:
            missing_eligible = eligible_keys - seen
            if missing_eligible:
                raise ValueError(
                    f"{roster_path} names flight absent from arrival manifest: "
                    f"{min(missing_eligible)!r}"
                )
        manifest_entries.append({
            "airport": airport,
            "arrival_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
            "arrival_candidate_count": len(records),
            "eligibility": eligibility,
            "source_records": source_records,
        })

    unused_rosters = roster_by_airport.keys() - manifest_airports
    if unused_rosters:
        raise ValueError(
            f"eligibility roster supplied without arrival manifest for {min(unused_rosters)}"
        )

    return {
        "schema_version": ARRIVAL_DATA_PROVENANCE_SCHEMA,
        "manifests": manifest_entries,
    }
