"""Pure optimizer-run provenance shared by the optimizer CLI and its root runner."""

from __future__ import annotations

from typing import Any

FITTING_SCHEMES = {
    "hs": "hermiteSimpsonNormalizedFullTransport",
    "trapezoidal": "trapezoidalNormalizedFullTransport",
    "rk4": "rk4NormalizedFullTransport",
}
DEFAULT_MAX_DURATION_S = 2000.0
DEFAULT_ROLLOUT_DT_S = 0.5
# MUST match collocation.components.DEFAULT_MAX_ITERATIONS. This module is deliberately
# import-light (the pipeline runner shells out and never imports casadi), so it cannot
# import it; scenario_solve.py DOES import the real one and is the single source.
DEFAULT_MAX_ITERATIONS = 3000
#: The plant the optimizer solves and replays on (``aerodynamic_model.casadi_lag_dynamics``, the user's decision of
#: 2026-11-03): stamped into every batch's recipe, so a record solved on another plant is never resumed into a batch
#: (a resume compares the whole recipe). Before it, every record was the point-mass
#: optimizer's and carries no ``dynamics``.
DYNAMICS = "first-order-lag/thrust-fraction/openap"
#: The margin of the terminal speed inside the threshold speed gate's window, as a fraction of the window's width: the
#: last node's V lies in ``[V_min + f·(V_max − V_min), V_max − f·(V_max − V_min)]``, where ``V_min`` and ``V_max`` are the
#: gate's own bounds (``judge.speed_gate.speed_gate_bounds``) at the solve mass and 1 g (the user, 2026-11-16: only V leaves
#: the terminal pin; a 10 % buffer on both bounds). A replay ends within a few cm/s of its plan, and a plan ON a gate edge
#: fails there: the old pin on the lower edge failed 9 of 30 KRDU Solve scenes on the speed gate by 0.0x m/s (2026-11-04),
#: and a min-time plan ends on the window's upper edge. Read by ``collocation.optimizer.terminal_speed_window``; stamped
#: into the recipe, so a record solved with another window never resumes.
TERMINAL_SPEED_WINDOW_MARGIN_FRACTION = 0.1
#: A replay that ends short of the threshold plane flies on with its last command held until it crosses it, for at most
#: this long (s; ``scenario_replay.rollout_controls`` ``hold_to``). The plan ends ON the threshold and its replay within
#: metres of it; the evaluation needs a crossing or an end within 1 m, and 6 of 30 KRDU Solve scenes ended 1.1-2.8 m
#: short (the user, 2026-11-04). Stamped into the recipe.
HOLD_TO_THRESHOLD_S = 5.0
#: The geometry of the constrained final (``procedure.segments``): the LPV cone of the runway's length (the CIFP Runway
#: record) and the glidepath as a straight line over the curved earth (``final_approach.glidepath``), the judge's own
#: (architecture review 1.3, 1.4, 2026-11-20; before: the 9023 ft floor and the flat formula, a record without this
#: field). Stamped into a constrained recipe, so a record solved on the old geometry never resumes.
FINAL_GEOMETRY = "runway-length-cone/curved-glidepath"


def build_optimization_config(
    *,
    constrained_iaf: bool,
    fitting: str,
    n_segments: int,
    n_seg_per_phase: int,
    state_substeps: int | None,
    max_duration_s: float,
    rollout_dt_s: float,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    iaf_selection: str = "shortest",
) -> dict[str, Any]:
    """Return the exact active solver/rollout recipe persisted in ``summary.json``."""
    if fitting not in FITTING_SCHEMES:
        raise ValueError(
            f"unknown fitting {fitting!r}; choose from {sorted(FITTING_SCHEMES)}"
        )
    config: dict[str, Any] = {
        "mode": "constrained_iaf" if constrained_iaf else "unconstrained",
        "dynamics": DYNAMICS,
        "fitting": fitting,
        "transcription_scheme": FITTING_SCHEMES[fitting],
        "control_mesh": (
            {"segments_per_phase": n_seg_per_phase}
            if constrained_iaf
            else {"segments": n_segments}
        ),
        "state_substeps": state_substeps,
        "max_duration_s": max_duration_s,
        "rollout_dt_s": rollout_dt_s,
        "terminal_speed_window_margin_fraction": TERMINAL_SPEED_WINDOW_MARGIN_FRACTION,
        "hold_to_threshold_s": HOLD_TO_THRESHOLD_S,
        # In the persisted recipe because it is verdict-relevant, not just a speed knob:
        # a lower cap turns slow-but-converging solves into failures, so a batch run at a
        # different cap is a different experiment and `--skip-optimize` must not reuse it.
        "max_iterations": max_iterations,
    }
    if constrained_iaf:
        config["iaf_selection"] = iaf_selection
        config["final_geometry"] = FINAL_GEOMETRY
    return config
