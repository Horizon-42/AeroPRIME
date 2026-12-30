"""The optimizer's read of a fixed window set: the recipe it is read with and the set's list it reads (the user,
2026-11-09: the optimizer's test on the real and the augmented multi-aircraft windows, D295; architecture plan step
4.5d: the optimizer claims and spends its test read itself).

The test days are read once for each model and reader (`labeller.test_reads`, the ledger beside the test artefact's
source). For the optimizer the model is its RECIPE (`RECIPE_FIELDS`: the solve's iteration cap, longest flight and
replay step, the traffic loop's row window, margin and rounds, and M3), and the reader is ``optimizer_windows_<list>``
(`reader`; the name of the learning runner that read the set before this step, so the reads it made stay in the same
ledger). The read is claimed before the first window is flown and spent once the readout is written; the batch's
``read`` mode (`optimization/traffic_optimization.py`) does both, for a list of the test days (``--test``); a list of
other days (val) is read with the same recipe and claimed nowhere. A list is read only as its set's checksum file
(`SUMS`, written by the set's builder `fixed_windows`) names it (`record.checked_list`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from traffic_windows.record import FIXED_LISTS, SUMS, checked_list

#: The recipe's fields: the solve's (iteration cap, longest flight, replay step), the traffic loop's, and M3.
RECIPE_FIELDS = ("max_iterations", "max_duration_s", "rollout_dt_s", "row_window_s", "margin", "max_rounds", "joint")
#: The two lists of a fixed set; the set's checksum file; a list read after its checksum (the window layer's).
LISTS, SUMS, checked_set = FIXED_LISTS, SUMS, checked_list
#: The format of a test read's ``config.json``: the set's list, the recipe and the artefact it was read on.
TEST_READ_SCHEMA = "optimizer-test-read-v1"


def reader(list_name: str) -> str:
    """The ledger's reader of the list ``list_name`` (module docstring)."""
    return f"optimizer_windows_{list_name}"


def read_recipe(path: Path) -> dict[str, Any]:
    """The recipe ``path``: exactly `RECIPE_FIELDS`, numbers > 0 and ``joint`` a boolean; refused otherwise."""
    recipe = json.loads(path.read_text(encoding="utf-8"))
    if sorted(recipe) != sorted(RECIPE_FIELDS):
        raise SystemExit(f"{path}: a recipe holds exactly {list(RECIPE_FIELDS)}, got {sorted(recipe)}")
    numbers = [name for name in RECIPE_FIELDS if name != "joint"]
    wrong = [name for name in numbers if isinstance(recipe[name], bool) or not isinstance(recipe[name], (int, float))
             or recipe[name] <= 0]
    if wrong or not isinstance(recipe["joint"], bool) or not isinstance(recipe["max_iterations"], int) \
            or not isinstance(recipe["max_rounds"], int):
        raise SystemExit(f"{path}: {wrong or 'joint, max_iterations or max_rounds'} not of their kind: {recipe}")
    return recipe
