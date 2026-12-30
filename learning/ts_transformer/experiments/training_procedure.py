"""Write each airport's procedure file of the Training view, for the sets already published.

The exports of stages B, C and D write an airport's procedure file beside the sets they write
(`campaign.training_procedure`). A set published before the file (prior sample v6, window sample v8: a procedure block of
its own, which the view no longer reads; the user, 2026-11-14) has none beside it, and the view opens no set of stages B,
C or D without it. This runner writes it: for each airport of the instruction artefact ``--instructions`` (its candidates)
the finals from the CIFP documents under ``--procedure-root``, as the exports compute them.

WRITES ``<root>/<airport>/training/procedure_v1.json`` where there is none, leaves one that holds the same text, and
refuses one that holds another; every airport is checked before any is written. An airport without a ``training/``
directory (no published set) is refused.

    python learning/run_ts.py training_procedure --instructions outputs/learning/POOLED/instruction_language/<id> \\
        [--root <airports root>] [--procedure-root <airports root of the CIFP documents>] [--airports KRDU ...]

Design: frontend.md §7 (the procedure file).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data_roots import PUBLISHED_AIRPORTS_ROOT
from flight_scenarios.procedure_final import DEFAULT_PROCEDURE_ROOT
from labeller.artefact import load_candidates
from labeller.procedure import airport_finals
from ts_transformer.campaign.training_procedure import procedure_text, require_procedure, write_procedure
from ts_transformer.repo_layout import REPO_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--instructions", type=Path, required=True, help="the instruction artefact (its candidates)")
    parser.add_argument("--root", type=Path, default=PUBLISHED_AIRPORTS_ROOT)
    parser.add_argument("--procedure-root", type=Path, default=DEFAULT_PROCEDURE_ROOT)
    parser.add_argument("--airports", nargs="+", default=None, help="default: every airport of the artefact")
    args = parser.parse_args(argv)
    instructions = args.instructions if args.instructions.is_absolute() else REPO_ROOT / args.instructions
    geometries = load_candidates(instructions)
    airports = sorted(geometries) if args.airports is None else args.airports
    unknown = sorted(set(airports) - set(geometries))
    if unknown:
        parser.error(f"airports not in the artefact: {', '.join(unknown)}")
    texts = {code: procedure_text(airport_finals(geometries[code], root=args.procedure_root)) for code in airports}
    for code, text in texts.items():                   # every airport writable before any is written
        training = args.root / code / "training"
        if not training.is_dir():
            parser.error(f"{training} does not exist: no set is published at {code}")
        require_procedure(training, text)
    for code, text in texts.items():
        print(f"→ {write_procedure(args.root / code / 'training', text)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
