"""The Solve optimizer's settings a page chooses (the user, 2026-11-04: "Collocation 方法, 每段 segment 数, IPOPT 迭代上限,
State substeps"): read whole at the request's boundary, refused by name, and handed to the job as the keywords of the
optimizer library's solve functions (`scenario_solve.solve_iaf`, `iaf_optimizer`; `traffic.loop` / `block` / `joint`
pass them on unchanged).

``{"fitting", "nSegPerPhase", "stateSubsteps", "maxIterations"}``, every field required:

* ``fitting`` — the collocation defect, a key of `optimization_run_config.FITTING_SCHEMES` (``hs`` Hermite–Simpson,
  ``trapezoidal``, ``rk4``);
* ``nSegPerPhase`` — control segments a procedure leg, a whole number ≥ 1;
* ``stateSubsteps`` — the state nodes a control segment, a whole number ≥ 1, or null: chosen by the optimizer
  (``components.select_state_substeps``: about a 3 s state step, at most 16);
* ``maxIterations`` — IPOPT's iteration cap, a whole number ≥ 1.

The page's defaults are the library's (`apps/frontend/src/data/solve.ts` `DEFAULT_OPTIMIZER_SETTINGS`, a mirror pinned by
`tests/test_solve_page_mirrors.py`).
"""

from __future__ import annotations

from typing import Any

from aeroviz_backend import paths  # noqa: F401  (the repository's root on sys.path)
from aeroviz_backend.http_errors import Refused
from optimization.optimization_run_config import FITTING_SCHEMES


def _whole(settings: dict[str, Any], key: str) -> int:
    value = settings[key]
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise Refused(f"settings.{key} must be a whole number ≥ 1, got {value!r}")
    return value


def read_settings(settings: Any) -> dict[str, Any]:
    """The solve keywords of a request's ``settings`` (module docstring); anything else is refused by name."""
    if not isinstance(settings, dict):
        raise Refused("settings must be an object")
    fields = {"fitting", "nSegPerPhase", "stateSubsteps", "maxIterations"}
    if set(settings) != fields:
        raise Refused(f"settings must have exactly the fields {sorted(fields)}, got {sorted(settings)}")
    if not isinstance(settings["fitting"], str) or settings["fitting"] not in FITTING_SCHEMES:
        raise Refused(f"settings.fitting must be one of {sorted(FITTING_SCHEMES)}, got {settings['fitting']!r}")
    return {
        "fitting": settings["fitting"],
        "n_seg_per_phase": _whole(settings, "nSegPerPhase"),
        "state_substeps": None if settings["stateSubsteps"] is None else _whole(settings, "stateSubsteps"),
        "max_iterations": _whole(settings, "maxIterations"),
    }
