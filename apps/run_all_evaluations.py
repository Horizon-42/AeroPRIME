#!/usr/bin/env python3
"""Evaluate every airport's observed batch on disk, in one sweep.

A thin orchestrator — discovery plus the harvest's own evaluation step, nothing
else. One batch per airport, its reports written INTO the batch directory:

  observed  (baseline)   data/harvest/<A>/approach/

The per-airport optimizer batches (``outputs/optimization/<A>/{fitted_adsb,runway,
runway_cons}``) and the one-tier ``outputs/learning/<A>/ts_pred_*`` were swept here
too until 2026-11-16; their producers are archived. A computed batch on disk is
evaluated directly with ``./py -m evaluation --input <dir>``.

Observed batches are evaluated the way the harvest itself does it (streamed
records, airport-loaded contexts, the producer's event-availability block) —
their roster does not name airports per row, so the generic CLI would
materialize the whole batch — and the report of their flights a model can fly
(``evaluation_report_flyable.json``) is then PUBLISHED to the frontend comparison
tree (``publish_observed_report``), because the viewer reads the published copy,
not the batch directory.

Nothing is rebuilt or downloaded: this judges the records that exist.

Notes:
  * The speed gate keys on the record's aircraft type (``source.aircraft_type`` on
    observed records); a record that
    names none, or a type without a published entry in
    ``simulation/aircraft/reference_speeds.json``, grades speed indeterminate and the report's
    ``speed_indeterminate_reasons`` says so.
  * ``--html`` renders the overlay report next to each JSON (one extra streamed
    pass per batch).

Usage:
    python apps/run_all_evaluations.py                      # everything found
    python apps/run_all_evaluations.py --airport KRDU KSJC  # subset of airports
    python apps/run_all_evaluations.py --html               # also render HTML
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
import import_roots  # noqa: E402
import_roots.install()

import evaluation.visualize as evaluation_visualize  # noqa: E402
from evaluation.cli import DEFAULT_CIFP, DEFAULT_CONFIG, DEFAULT_METAR_ROOT  # noqa: E402
from trajectory_data_process.harvest.assessment_context import contexts_for_airport  # noqa: E402
from data_roots import HARVEST_ROOT, PUBLISHED_AIRPORTS_ROOT  # noqa: E402
from judge.wind import load_wind_tables  # noqa: E402
from trajectory_data_process.harvest.airports import load_airport  # noqa: E402
from trajectory_data_process.harvest.observed import (  # noqa: E402
    FLYABLE_REPORT_NAME,
    REPORT_NAME,
    SUMMARY_NAME,
    evaluate_observed as evaluate_observed_reports,
    write_observed_reports,
)
from trajectory_data_process.harvest.publish import publish_observed_report  # noqa: E402
from trajectory_data_process.harvest.store import HarvestPaths  # noqa: E402

HTML_NAME = "evaluation_report.html"


def discover(airports: list[str] | None) -> list[str]:
    """Every airport whose observed batch (``approach/``) has a summary.json, in the requested slice."""
    if airports is None:
        airports = sorted(p.name for p in HARVEST_ROOT.iterdir() if p.is_dir()) if HARVEST_ROOT.is_dir() else []
    return [code for code in airports if (HarvestPaths(HARVEST_ROOT, code).approach / SUMMARY_NAME).is_file()]


def evaluate_observed(airport: str, *, html: bool) -> None:
    """The harvest's own evaluation step, minus any rebuilding."""
    paths = HarvestPaths(HARVEST_ROOT, airport)
    # The same authoritative data the generic CLI resolves, so both sweep paths
    # grade against identical contexts (evaluation.cli owns the defaults).
    contexts = contexts_for_airport(load_airport(airport, config_file=DEFAULT_CONFIG, cifp_file=DEFAULT_CIFP))
    winds = load_wind_tables(DEFAULT_METAR_ROOT)
    report, flyable = evaluate_observed_reports(paths, contexts=contexts, winds=winds)
    for each in (report, flyable):
        each["input"] = str(paths.approach)
    write_observed_reports(paths, report, flyable)
    for name, each in ((REPORT_NAME, report), (FLYABLE_REPORT_NAME, flyable)):
        counts = each["verdict_counts"]
        print(f"evaluated {each['total']} trajectories -> {paths.approach / name}")
        print(f"  verdicts      pass {counts['pass']}  fail {counts['fail']}  "
              f"indeterminate {counts['indeterminate']}")
    # The frontend reads the PUBLISHED copy, not the batch directory — same seam the
    # harvest uses: the flights a model can fly (observed.evaluate_observed).
    published = publish_observed_report(
        flyable, published_airports_root=PUBLISHED_AIRPORTS_ROOT, airport=airport
    )
    print(f"  published     -> {published}")
    if html:
        payload = evaluation_visualize.build_payload(
            paths.approach, contexts=contexts, winds=winds
        )
        (paths.approach / HTML_NAME).write_text(
            evaluation_visualize.render_html(
                payload,
                title=f"{airport} observed, every arrival-roster flight",
                source_label=str(paths.approach),
            ),
            encoding="utf-8",
        )
        print(f"  html          -> {paths.approach / HTML_NAME}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="A computed batch: ./py -m evaluation --input <dir>.",
    )
    parser.add_argument("--airport", nargs="+", metavar="ICAO",
                        help="airports to sweep (default: every one found on disk)")
    parser.add_argument("--html", action="store_true",
                        help="also render the HTML overlay report per batch")
    args = parser.parse_args(argv)

    airports = discover([code.upper() for code in args.airport] if args.airport else None)
    if not airports:
        print("no observed batches found for the requested slice")
        return 1

    failures: list[tuple[str, str]] = []
    for index, airport in enumerate(airports, 1):
        print(f"\n━━ [{index}/{len(airports)}] {airport} observed")
        try:
            evaluate_observed(airport, html=args.html)
        except Exception as exc:  # noqa: BLE001 — sweep: report per batch, keep going
            failures.append((airport, f"{type(exc).__name__}: {exc}"))
            print(f"✗ {airport}: {failures[-1][1]}")

    print(f"\n{'━' * 60}")
    print(f"evaluated {len(airports) - len(failures)}/{len(airports)} batch(es)")
    for airport, error in failures:
        print(f"  ✗ {airport}: {error}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
