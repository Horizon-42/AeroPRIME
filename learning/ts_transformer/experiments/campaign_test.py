"""Read a chosen round of a stage D campaign on a list of a fixed multi-aircraft window set (the user, 2026-11-15: our
model on the same fixed windows as the optimizer and MAIFormer; KAUS, the held-out airport, too): the read of
`campaign.multi_list_read` (which windows, how each is flown and judged, the procedure rules, a module switched off, the test
read and the smoke), its readout written. `evaluation.windows.two_tier` runs the same read and writes the window tracks
besides.

THE TEST READ (``--test``) is once a model, list, rules, speed mask and switch under the reader ``campaign_test_<list>``
(`multi_list_read.reader`), spent once the readout is written.

Writes into ``--out`` (new): ``config.json``; ``windows.jsonl`` (a line a window: its place, airport, span, kind and each
commanded aircraft's key, outcome, reward and go-arounds, its steps of loss by pair); ``readout.json`` (by airport, span
and kind, each with ``all``: stage D's readout of the flown aircraft, ``readout``, and the shares of the aircraft
flown, ``test``, `multi_list_read.test_shares`).

    python learning/run_ts.py campaign_test --campaign outputs/learning/POOLED/multi/<campaign id> --round <r> \\
        --windows outputs/learning/POOLED/multi/test_windows_v24_20261115 --list real --test --out <a new directory> \\
        --speak-workers 5 --profile <gpu profile> --cpu-profile <cpu profile>

Design: multi_control.md §3.1 (D232, D295, D296); outline.md (D85); contracts C32.
"""

from __future__ import annotations

import argparse
import json

from io_utils import utc_now, write_json_atomic
from labeller.test_reads import spend_test_read
from ts_transformer.campaign.multi_list_read import READ_SCHEMA, add_read_arguments, checked_read_arguments, read_list, \
    test_shares

#: The format of ``config.json`` and ``readout.json`` (`multi_list_read.READ_SCHEMA`).
TEST_SCHEMA = READ_SCHEMA
#: This runner's reader in a test artefact's ledger (`multi_list_read.reader`).
READER = "campaign_test"


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    add_read_arguments(parser)
    return checked_read_arguments(parser, parser.parse_args(argv))


def main(argv: list[str] | None = None) -> int:
    read = read_list(parse_args(argv), READER)
    out = read.out
    out.mkdir(parents=True)
    write_json_atomic(out / "config.json", {"schema": TEST_SCHEMA, "written_utc": utc_now(), **read.config})
    with open(out / "windows.jsonl", "w", encoding="utf-8") as handle:
        for line in read.lines:
            handle.write(json.dumps(line) + "\n")
    summary = {"schema": TEST_SCHEMA, "readout": read.readout, "test": test_shares(read.lines)}
    write_json_atomic(out / "readout.json", summary)
    if read.claim is not None:
        spend_test_read(read.claim)
    cell = summary["test"]["all"]["all"]["all"]
    print(json.dumps({"out": str(out), "windows": cell["windows"], "aircraft": cell["aircraft"],
                      "landed_share": cell["landed_share"], "lost_separation_share": cell["lost_separation_share"],
                      "not_flown": cell["not_flown"], "flown": cell["flown"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
