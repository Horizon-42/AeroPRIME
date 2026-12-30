"""`./py -m ts_transformer.experiments <name> [args]` — the runners' one entry point.

Run by path (`python learning/ts_transformer/experiments/__main__.py <name>`, which is
what `learning/run_ts.py` does) it puts the repository's lanes (`import_roots.py`) on `sys.path` itself;
run as a module it needs them on the path already.
"""

from __future__ import annotations

import importlib
import pkgutil
import sys
from pathlib import Path

if __package__ in (None, ""):  # run by path: the repository's lanes go on the path
    _REPO_ROOT = Path(__file__).resolve().parents[3]
    if str(_REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(_REPO_ROOT))
    import import_roots

    import_roots.install()

PACKAGE = "ts_transformer.experiments"
#: Modules here that are not runners. The code that the runners share is in the package `campaign/`.
NOT_RUNNERS = {"__main__"}


def runner_names() -> list[str]:
    package = importlib.import_module(PACKAGE)
    return sorted(
        info.name for info in pkgutil.iter_modules(package.__path__)
        if info.name not in NOT_RUNNERS
    )


def describe(name: str) -> str:
    doc = importlib.import_module(f"{PACKAGE}.{name}").__doc__ or ""
    return doc.strip().splitlines()[0] if doc.strip() else ""


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    names = runner_names()
    if not argv or argv[0] in ("-h", "--help", "--list"):
        width = max(len(name) for name in names)
        print("usage: learning/run_ts.py <name> [args]   (each runner takes --help)\n")
        for name in names:
            print(f"  {name:<{width}}  {describe(name)}")
        return 0 if argv else 2
    name = argv[0].replace("-", "_")
    if name not in names:
        print(f"unknown runner {argv[0]!r}; one of: {', '.join(names)}", file=sys.stderr)
        return 2
    module = importlib.import_module(f"{PACKAGE}.{name}")
    # Every runner parses `sys.argv[1:]` when its `main` takes no arguments; the ones that
    # take `argv` read it the same way, so one calling convention covers both.
    sys.argv = [f"learning/run_ts.py {name}", *argv[1:]]
    result = module.main()
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())
