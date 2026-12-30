"""The frontend's mirrors of the multi-aircraft optimizer's vocabulary, pinned (design §10).

The viewer cannot import the optimizer's constants, so `src/utils/trafficOutcome.ts` (the outcomes of a window, the failure
reasons it names) restates them; `src/data/trafficArrivals.ts` calls the backend's arrivals route. A mirror that differs
from its source shows the user a name the optimizer does not have. Read as text, not imported: the optimizer modules pull
in casadi, and this package must not depend on the modeling tree. The comparison of a list is ORDER-SENSITIVE on purpose.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "apps" / "frontend" / "src"
OPTIMIZATION = ROOT / "optimization"
_COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def ts_strings(path: Path, name: str) -> list[str]:
    """The string literals of `export const <name> = [...] as const` in a TypeScript file."""
    match = re.search(rf"export const {name} = \[(?P<body>.*?)\]\s*as\s+const", read(path), re.DOTALL)
    assert match is not None, f"{name} not found in {path}"
    return re.findall(r'"([^"]+)"', _COMMENT.sub("", match.group("body")))


def test_the_outcome_names_cover_the_loops_outcomes_in_its_order():
    source = read(OPTIMIZATION / "traffic" / "loop.py")
    match = re.search(
        r"SEPARATED_AT_BASELINE, SEPARATED, UNRESOLVED, SOLVE_FAILED, WAKE_AT_FIXED_TIME = \((?P<body>.*?)\)", source, re.DOTALL)
    assert match is not None
    outcomes = re.findall(r'"([^"]+)"', match.group("body"))
    assert len(outcomes) == 5
    assert ts_strings(SRC / "utils" / "trafficOutcome.ts", "TRAFFIC_OUTCOMES") == outcomes


def test_the_failure_reasons_the_names_match_are_the_ones_the_batch_writes():
    # `BaselineFailed` is the exception of loop.py; the block records prefix their reason with the stage that failed
    block = read(OPTIMIZATION / "traffic" / "block.py")
    ts = read(SRC / "utils" / "trafficOutcome.ts")
    for prefix in ("BaselineFailed: slot solve", "BaselineFailed: ETA solve"):
        assert f'f"{prefix}' in block, prefix
        assert f'"{prefix}"' in ts, prefix
    assert "class BaselineFailed" in read(OPTIMIZATION / "traffic" / "loop.py")
    assert 'f"block failed: {error}"' in read(OPTIMIZATION / "traffic_optimization.py")
    assert '"block failed:"' in ts


def test_the_arrivals_route_the_client_calls_is_the_backends():
    assert '"/traffic/arrivals"' in read(ROOT / "apps" / "aeroviz_backend" / "http_server.py")
    assert "/traffic/arrivals?airport=" in read(SRC / "data" / "trafficArrivals.ts")
