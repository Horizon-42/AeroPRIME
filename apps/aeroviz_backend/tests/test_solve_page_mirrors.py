"""The Solve page's mirrors of the engine's names (`apps/frontend/src/data/solve.ts`)."""

from __future__ import annotations

from aeroviz_backend.solve import service as solve_service


def test_the_page_mirrors_the_modes_models_and_spans():
    import re

    from aeroviz_backend.solve import engine

    text = (solve_service.REPO_ROOT / "apps/frontend/src/data/solve.ts").read_text(encoding="utf-8")

    def listed(name: str) -> list[str]:
        found = re.search(rf"export const {name} = \[([^\]]*)\]", text)
        assert found, name
        return re.findall(r'"?([\w.]+)"?', found.group(1))

    assert listed("SOLVE_MODES") == list(engine.MODES)
    assert listed("SOLVE_MODELS") == list(engine.MODELS)
    assert [float(s) for s in listed("SOLVE_SPANS_S")] == list(engine.SPANS_S)
    defaults = re.search(r"SOLVE_DEFAULT_MODEL: Record<SolveMode, SolveModel> = \{([^}]*)\}", text)
    assert dict(re.findall(r"(\w+): \"(\w+)\"", defaults.group(1))) == engine.DEFAULT_MODEL


def test_the_page_mirrors_the_solvers_of_the_answers():
    import re

    from aeroviz_backend.solve import engine, optimizer_job

    text = (solve_service.REPO_ROOT / "apps/frontend/src/data/solve.ts").read_text(encoding="utf-8")
    found = re.search(r'export type SolveSolver = "(\w+)" \| "(\w+)";', text)
    assert found and found.groups() == (engine.SOLVER, optimizer_job.SOLVER)
    for outcome in optimizer_job.OUTCOMES.values():                # the optimizer's outcomes have the page's names
        assert f"  {outcome}: " in text


def test_the_page_mirrors_the_optimizer_s_methods_and_the_library_s_defaults():
    import re

    import optimization.scenario_solve as ss
    from optimization.collocation.optimizer import DEFAULT_N_SEG_PER_PHASE
    from optimization.optimization_run_config import FITTING_SCHEMES

    text = (solve_service.REPO_ROOT / "apps/frontend/src/data/solve.ts").read_text(encoding="utf-8")
    found = re.search(r"export const OPTIMIZER_FITTINGS = \[([^\]]*)\]", text)
    assert found and re.findall(r'"(\w+)"', found.group(1)) == list(FITTING_SCHEMES)
    defaults = re.search(r"DEFAULT_OPTIMIZER_SETTINGS: OptimizerSettings = \{([^}]*)\}", text)
    assert defaults
    assert dict(re.findall(r"(\w+): (\"?[\w]+\"?)", defaults.group(1))) == {
        "fitting": f'"{ss.DEFAULT_FITTING}"', "nSegPerPhase": str(DEFAULT_N_SEG_PER_PHASE), "stateSubsteps": "null",
        "maxIterations": str(ss.DEFAULT_MAX_ITERATIONS)}
