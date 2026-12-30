"""The registry of the Solve view's model lines (`models.json`): read by the service (no torch) and by the worker's engine
alike (audit D4, 2026-11-04). Stdlib only."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REGISTRY = Path(__file__).with_name("models.json")
REGISTRY_SCHEMA = "aeroviz-solve-models-v1"


def read_registry(path: Path = REGISTRY) -> list[dict[str, Any]]:
    """The model lines of the registry, in its order; a file of another schema is refused by name."""
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["schema"] != REGISTRY_SCHEMA:
        raise ValueError(f"{path} is not a {REGISTRY_SCHEMA} file")
    return list(record["lines"])
