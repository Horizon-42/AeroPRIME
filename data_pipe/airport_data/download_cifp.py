"""Download one FAA CIFP cycle into ``data/CIFP/CIFP_<cycle>/``, whole (the user, 2026-11-20).

    ./py -m airport_data.download_cifp --cycle 260806

The cycle's zip is downloaded, every member extracted beside it, and the directory must then hold both files the
readers need: ``FAACIFP18`` (runway records, path points, procedures) and ``IN_CIFP.txt`` (the procedure index). The
2608 cycle was once extracted by hand with ``FAACIFP18`` and the Readme only, so ``IN_CIFP.txt`` was missing until
2026-11-20; this step makes that impossible.

Written into a sibling temporary directory and renamed into place at the end, so a failed download leaves nothing. An
existing cycle directory is refused (data is never overwritten). ``download.json`` beside the files records the URL,
the UTC time, the zip's SHA-256 and every member's size. The cycle in force is still the one line
`data_roots.CIFP_ROOT`: this step does not change it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable

from data_roots import DATA
from io_utils import utc_now

#: The FAA's CIFP download, by cycle (YYMMDD of the cycle's effective date).
CIFP_URL = "https://aeronav.faa.gov/Upload_313-d/cifp/CIFP_{cycle}.zip"
#: The files every reader of a cycle needs.
REQUIRED = ("FAACIFP18", "IN_CIFP.txt")
#: The record of the download, beside the files.
RECORD_NAME = "download.json"
CIFP_PARENT = DATA / "CIFP"
TIMEOUT_S = 120

#: ``fetch(url, path)`` writes the body at ``url`` to ``path``.
Fetch = Callable[[str, Path], None]


def fetch_url(url: str, path: Path) -> None:
    """The body at ``url`` written to ``path``."""
    request = urllib.request.Request(url, headers={"User-Agent": "AeroViz-4D CIFP downloader"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response, path.open("wb") as out:
        shutil.copyfileobj(response, out)


def download_cycle(cycle: str, *, parent: Path = CIFP_PARENT, url: str | None = None,
                   fetch: Fetch = fetch_url) -> Path:
    """``parent/CIFP_<cycle>/`` with the cycle's zip, every member of it and ``download.json`` (module docstring)."""
    if not re.fullmatch(r"\d{6}", cycle):
        raise ValueError(f"a cycle is YYMMDD (e.g. 260806), not {cycle!r}")
    target = parent / f"CIFP_{cycle}"
    if target.exists():
        raise FileExistsError(f"{target} exists: a cycle is downloaded once, never overwritten")
    url = url or CIFP_URL.format(cycle=cycle)
    parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".CIFP_{cycle}.", dir=parent))
    try:
        archive = work / f"CIFP_{cycle}.zip"
        fetch(url, archive)
        digest = hashlib.sha256(archive.read_bytes()).hexdigest()
        with zipfile.ZipFile(archive) as opened:
            members = opened.infolist()
            for member in members:
                name = Path(member.filename)
                if name.is_absolute() or ".." in name.parts or len(name.parts) != 1:
                    raise ValueError(f"{url}: the member {member.filename!r} is not a plain file name")
            opened.extractall(work)
        missing = [name for name in REQUIRED if not (work / name).is_file()]
        if missing:
            raise ValueError(f"{url}: the cycle has no {', '.join(missing)}")
        (work / RECORD_NAME).write_text(json.dumps({
            "url": url, "downloaded_utc": utc_now(), "zip_sha256": digest,
            "members": {m.filename: m.file_size for m in members}}, indent=2) + "\n", encoding="utf-8")
        work.chmod(0o755)                                # mkdtemp makes it 0700
        work.rename(target)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cycle", required=True, help="the cycle, YYMMDD of its effective date (e.g. 260806)")
    parser.add_argument("--url", default=None, help=f"another URL than {CIFP_URL}")
    args = parser.parse_args(argv)
    target = download_cycle(args.cycle, url=args.url)
    print(f"{target}: {', '.join(REQUIRED)} present. The cycle in force is `data_roots.CIFP_ROOT` (change it there "
          f"to use this one).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
