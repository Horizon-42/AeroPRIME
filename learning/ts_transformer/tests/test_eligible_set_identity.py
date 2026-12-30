"""An eligibility roster's identity is the SET it selects, never the file's bytes.

2026-09-07: the observed evaluation reports were regenerated (v6 -> v9) over eligible sets
that did not change by one flight. That moved every roster's `sources.evaluation_report_sha256`,
hence its bytes, hence the `roster_sha256` the byte-bound provenance compared — and every
checkpoint trained before the regeneration was refused, on data that had not changed. The tests here are what makes
that impossible: byte moves are invisible to `arrival_data_provenance` (the instruction artefact's record), one
changed flight is not. (The checkpoint comparison `require_matching_data_provenance` and its legacy v3 path lost their
readers with the one-tier pipeline; their tests were deleted 2026-11-15.)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


from flight_series.data_provenance import arrival_data_provenance, eligible_set_digest
from trajectory_data_process.identity import flight_key
from flight_series.lateral_eligibility import (
    EVALUATION_REPORT_SCHEMA,
    build_lateral_pass_roster,
    default_evaluation_report_path,
    default_lateral_pass_roster_path,
)
from ts_transformer.tests.support_synthetic import synthetic_arrivals


AIRPORT, RUNWAY = "KRDU", "05L"


def _harvest(
    tmp_path: Path, flights: list[dict], *, ineligible: int = 2
) -> tuple[Path, Path]:
    """A real arrivals manifest plus the lateral-pass roster the evaluator derives from it.

    The last ``ineligible`` flights fail the lateral gate, so the roster genuinely filters
    and a swapped key can keep the counts unchanged.
    """
    arrivals = tmp_path / "arrivals"
    approach = tmp_path / "approach"
    arrivals.mkdir(parents=True, exist_ok=True)
    approach.mkdir(parents=True, exist_ok=True)
    keys = [flight_key(flight, index) for index, flight in enumerate(flights)]
    manifest = arrivals / "manifest.json"
    manifest.write_text(
        json.dumps({
            "airport": AIRPORT,
            "records": [
                {
                    "flight_key": key,
                    "source_sha256": hashlib.sha256(key.encode()).hexdigest(),
                }
                for key in keys
            ],
        }),
        encoding="utf-8",
    )
    report = default_evaluation_report_path(manifest)
    report.write_text(
        json.dumps({
            "schema_version": EVALUATION_REPORT_SCHEMA,
            "subject": "observed",
            "trajectories": [
                {
                    "airport": AIRPORT,
                    "flight_key": key,
                    "lateral_result": "pass" if index < len(keys) - ineligible else "fail",
                }
                for index, key in enumerate(keys)
            ],
        }),
        encoding="utf-8",
    )
    roster = default_lateral_pass_roster_path(manifest)
    build_lateral_pass_roster(manifest, report, roster)
    return manifest, roster


def _reserialise(roster: Path) -> None:
    """Rewrite the roster the way a regenerated observed evaluation does.

    Same eligible set; a new upstream report digest, the keys in another order, and a
    different indentation — i.e. every byte-level property the retired identity compared.
    """
    document = json.loads(roster.read_text(encoding="utf-8"))
    document["sources"]["evaluation_report_sha256"] = "f" * 64
    document["sources"]["evaluation_report_schema"] = "evaluation-report-v9-regenerated"
    document["eligible_flight_keys"] = list(reversed(document["eligible_flight_keys"]))
    roster.write_text(json.dumps(document, indent=4) + "\n\n", encoding="utf-8")


def _swap_one_eligible_key(roster: Path, manifest: Path) -> None:
    """Change WHICH flights are eligible without changing HOW MANY."""
    document = json.loads(roster.read_text(encoding="utf-8"))
    candidates = [
        row["flight_key"]
        for row in json.loads(manifest.read_text(encoding="utf-8"))["records"]
    ]
    replacement = next(
        key for key in candidates if key not in set(document["eligible_flight_keys"])
    )
    document["eligible_flight_keys"] = sorted(
        document["eligible_flight_keys"][1:] + [replacement]
    )
    roster.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def test_a_reserialised_roster_gives_the_identical_provenance(tmp_path: Path) -> None:
    """The failure of 2026-09-07, in one assertion: new bytes, same eligible set."""
    flights = synthetic_arrivals(AIRPORT, RUNWAY, n_flights=6, seed=3)
    manifest, roster = _harvest(tmp_path, flights)
    before_bytes = roster.read_bytes()

    before = arrival_data_provenance(manifest, eligibility_rosters=[roster])
    _reserialise(roster)
    after = arrival_data_provenance(manifest, eligibility_rosters=[roster])

    assert roster.read_bytes() != before_bytes
    assert after == before
    assert after["manifests"][0]["eligibility"]["eligible_set_sha256"] == (
        eligible_set_digest(
            row["flight_key"] for row in after["manifests"][0]["source_records"]
        )
    )


def test_one_swapped_eligible_key_moves_the_identity_although_the_counts_are_unchanged(
    tmp_path: Path,
) -> None:
    flights = synthetic_arrivals(AIRPORT, RUNWAY, n_flights=6, seed=3)
    manifest, roster = _harvest(tmp_path, flights)
    stored = arrival_data_provenance(manifest, eligibility_rosters=[roster])

    before_counts = json.loads(roster.read_text(encoding="utf-8"))["counts"]
    _swap_one_eligible_key(roster, manifest)
    current = arrival_data_provenance(manifest, eligibility_rosters=[roster])

    assert json.loads(roster.read_text(encoding="utf-8"))["counts"] == before_counts
    assert current["manifests"][0]["eligibility"]["eligible_set_sha256"] != (
        stored["manifests"][0]["eligibility"]["eligible_set_sha256"]
    )


def test_a_regraded_reject_leaves_the_identity(tmp_path: Path) -> None:
    """The roster's REJECT tallies are report-derived and must not be an identity.

    `excluded_lateral_indeterminate` / `evaluation_only` count flights that were never
    eligible; a regenerated report that moves one of them leaves the eligible set exactly
    as it was. Comparing the roster's `counts` would refuse a checkpoint for it — the
    incident's own failure mode, one level down.
    """
    flights = synthetic_arrivals(AIRPORT, RUNWAY, n_flights=6, seed=3)
    manifest, roster = _harvest(tmp_path, flights)
    stored = arrival_data_provenance(manifest, eligibility_rosters=[roster])

    report = default_evaluation_report_path(manifest)
    document = json.loads(report.read_text(encoding="utf-8"))
    regraded = 0
    for row in document["trajectories"]:
        if row["lateral_result"] == "fail":
            row["lateral_result"] = "indeterminate"     # still not eligible
            regraded += 1
    assert regraded
    report.write_text(json.dumps(document), encoding="utf-8")
    build_lateral_pass_roster(manifest, report, roster)
    current = arrival_data_provenance(manifest, eligibility_rosters=[roster])

    roster_counts = json.loads(roster.read_text(encoding="utf-8"))["counts"]
    assert roster_counts["excluded_lateral_indeterminate"] == regraded
    assert current == stored
