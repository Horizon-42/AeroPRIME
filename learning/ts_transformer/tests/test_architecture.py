"""The package's layout rules, enforced rather than described.

The imports between the layers of the two-tier line (the instruction language, the executor, the prior, the
post-training, the multi-aircraft control, the campaigns and the runners), the position-only baselines, the
qualified imports and no digest of code where the checks run.
"""
from __future__ import annotations

import ast
from pathlib import Path
import re
import sys

TS_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TS_DIR.parents[1]
if str(TS_DIR.parent) not in sys.path:
    sys.path.insert(0, str(TS_DIR.parent))

#: The shared simulation environment (architecture step 2): the vocabulary, the executor, the judges.
SIMULATION = REPO_ROOT / "simulation"


def _module_files() -> list[Path]:
    return [
        path
        for path in TS_DIR.rglob("*.py")
        if "__pycache__" not in path.parts
        and "vendor" not in path.parts
        and "tests" not in path.parts
    ]


def _run_candidates() -> list[Path]:
    """The package and its tests: what imports by name, wider than `_module_files`."""
    return [
        *_module_files(),
        *sorted(p for p in (TS_DIR / "tests").glob("*.py")),
    ]


def _imported_names(path: Path) -> set[str]:
    """Every module name a file imports, with relative imports resolved.

    `from .common import x` inside `cli/` reads as `node.module == "common"` and
    `node.level == 1`; without the resolution below the layering checks would see a
    top-level `common` that does not exist and miss a real edge.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    # Root `run_ts_*.py` runners live outside the package and have no relative imports.
    package = (
        path.parent.relative_to(TS_DIR).parts
        if path.is_relative_to(TS_DIR) else ()
    )
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                prefix = package[: len(package) - node.level + 1]
                base = ".".join((*prefix, node.module)) if node.module else ".".join(prefix)
                names.add(base)
                names.update(f"{base}.{alias.name}" for alias in node.names)
            elif node.module:
                # `from ts_transformer.training import train` names the loop module as
                # surely as `from ts_transformer.training.train import …` does.
                names.add(node.module)
                names.update(f"{node.module}.{alias.name}" for alias in node.names)
        elif isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
    # The layering rules below are written in package-relative names (`control.envelope`,
    # `dataset`); every live import of the package is qualified (`flight_series.series`).
    return {_package_relative(name) for name in names}


PACKAGE = "ts_transformer"


def _package_relative(name: str) -> str:
    return name[len(PACKAGE) + 1:] if name.startswith(PACKAGE + ".") else name


def _package_module_names() -> set[str]:
    """The flat names the modules used to be importable under, from the directory itself."""
    names = {p.stem for p in TS_DIR.glob("*.py")} - {"__init__", "__main__"}
    names |= {p.name for p in TS_DIR.iterdir() if (p / "__init__.py").is_file()}
    return names


def _flat_import_candidates() -> list[Path]:
    """Everything that imports the package and is RUN: the modules, the tests, the experiment
    runners and the `learning/run_ts.py` door."""
    return [
        *_run_candidates(),
        REPO_ROOT / "apps/publish_ts_experiment_trajectories.py",
        REPO_ROOT / "learning/run_ts.py",
    ]


def test_docs_holds_no_python():
    """`docs/` holds documents (L20): measurement code is a runner under `experiments/` or package code with tests,
    and a finished one-off is deleted. The thirteen scripts that sat there were moved on 2026-09-26."""
    assert sorted((REPO_ROOT / "docs" / "learning" / "ts_transformer").rglob("*.py")) == []


def test_no_module_is_imported_by_its_flat_name():
    """`ts_transformer` is a package (2026-09-09, review §4.1): every import of one of its
    modules is qualified. A flat `from repo_layout import REPO_ROOT` would only resolve while
    `ts_transformer/` itself sat on `sys.path` — and then it would load a SECOND copy of
    the module beside `ts_transformer.repo_layout`, with its own dataclasses, registries and
    module constants, and every `isinstance` and identity check between the two would
    silently fail. So the flat names are refused outright."""
    flat = _package_module_names()
    offending: dict[str, set[str]] = {}
    for path in _flat_import_candidates():
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and not node.level and node.module:
                if node.module.split(".")[0] in flat:
                    found.add(node.module)
            elif isinstance(node, ast.Import):
                found.update(a.name for a in node.names if a.name.split(".")[0] in flat)
        if found:
            offending[path.relative_to(REPO_ROOT).as_posix()] = found
    assert not offending, f"flat imports of package modules: {offending}"


def test_the_package_directory_itself_is_never_put_on_sys_path():
    """The companion rule: no bootstrap may insert `ts_transformer/` into `sys.path` — the
    package's PARENT, `learning/`, is what resolves the qualified names."""
    offending = []
    for path in _flat_import_candidates():
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if "sys.path" not in line:
                continue
            if '"learning" / "ts_transformer")' in line:
                offending.append(f"{path.relative_to(REPO_ROOT)}:{number}")
    assert not offending, offending


def test_the_runners_are_consumers_of_the_package_never_the_reverse():
    """`experiments/` holds the re-runnable runners (review §4.5). A runner may import
    anything in the package; nothing in the package may import a runner — a module that
    did would make a library function depend on a campaign driver's argparse and paths."""
    for path in _module_files():
        if path.is_relative_to(TS_DIR / "experiments"):
            continue
        offending = {n for n in _imported_names(path) if n.split(".")[0] == "experiments"}
        assert not offending, (
            f"{path.relative_to(TS_DIR)} imports {sorted(offending)}; runners are consumers "
            f"of the package, never dependencies of it"
        )
    assert not list(REPO_ROOT.glob("run_ts_*.py")), (
        "a run_ts_*.py runner returned to the repository root; it belongs under "
        "ts_transformer/experiments/ behind learning/run_ts.py <name>"
    )


def _runners_imported(path: Path) -> list[str]:
    return sorted(n for n in _imported_names(path) if n.split(".")[0] == "experiments" and n != "experiments")


def test_no_runner_imports_another_runner(tmp_path):
    """Code review §6.1 (the user, 2026-11-04: "用最好最优秀的架构"): a runner is a leaf — what two runners share lives
    in the package (`campaign/` for the two tiers' runners, L33), never in one of them."""
    runners = sorted((TS_DIR / "experiments").glob("*.py"))
    assert len(runners) > 10, "no runners found; this test would pass vacuously"
    for path in runners:
        assert not _runners_imported(path), f"{path.relative_to(TS_DIR)} imports the runners {_runners_imported(path)}"
    probe = tmp_path / "probe.py"
    probe.write_text("from ts_transformer.experiments import campaign_train\n"
                     "from ts_transformer.experiments.prior_select import main\n"
                     "import ts_transformer.experiments.multi_speed\n")
    assert _runners_imported(probe) == ["experiments.campaign_train", "experiments.multi_speed", "experiments.prior_select",
                                        "experiments.prior_select.main"]


#: The packages of the two-tier line that moved down into the shared environment (architecture step 2, 2026-11-11):
#: the language (`simulation/vocabulary/`), the executor's flying part (`simulation/executor/`), the dynamics it rolls
#: (`simulation/dynamics/`), the judges (`simulation/judge/`, the evaluation's core, and `simulation/landing_judge.py`,
#: out of `judge/` since architecture review 2.4) and the plain utilities (`simulation/io_utils.py`). The layering rules below read them as groups of the package, as before the move.
MOVED_DOWN = {"vocabulary", "executor", "dynamics", "judge", "landing_judge", "io_utils"}
#: The package of the two-tier line that moved out into the data lane (architecture step 2.5): the labeller
#: (`data_pipe/labeller/`: the old `instructions/`, `prior/procedure.py`, `autopilot/flights.py`; `closed_loop.py` went
#: back to `autopilot/` in architecture review 2.3, 2026-11-20).
MOVED_OUT = {"labeller"}


def _groups() -> set[str]:
    """The top-level names a layering rule below checks: the package's groups and modules, `MOVED_DOWN` and
    `MOVED_OUT`."""
    return ({p.name for p in TS_DIR.iterdir() if (p / "__init__.py").is_file()} | {p.stem for p in TS_DIR.glob("*.py")}
            | MOVED_DOWN | MOVED_OUT)


INSTRUCTIONS = REPO_ROOT / "data_pipe" / "labeller"
#: The traffic windows (architecture step 4): the window layer below every method.
TRAFFIC_WINDOWS = REPO_ROOT / "data_pipe" / "traffic_windows"
#: The labeller sits below every model (framework document §2): it reads the torch-free data-plane module its signals
#: come through (`flight_series.channels`, in the data lane since architecture review 2.3), the vocabulary, itself and
#: the plain utilities (the day split that deals them is `scenes.day_split`: `TRAFFIC_SCENE_MAY_IMPORT`).
INSTRUCTIONS_MAY_IMPORT = {"flight_series.channels", "vocabulary", "io_utils"}
#: By file, what the labeller's module that flies the executor adds (it was `autopilot/` before step 2.5, under
#: `AUTOPILOT_MAY_IMPORT`; torch with it): the executor's inputs rebuilt from the data plane (`flight_series.series`
#: imports torch). Nothing of the learning lane (the closed-loop reading went back to `autopilot/`, review 2.3).
LABELLER_FLYING_MAY_IMPORT = {"flights.py": {"executor", "dynamics", "judge", "flight_series.series",
                                             "flight_series.series_settings"}}
#: The data-plane package the labeller's rule reads module by module, as it read the package's own `data/` before.
DATA_PLANE = "flight_series"


def _labeller_refused(file_name: str, name: str) -> bool:
    """Whether the labeller's module ``file_name`` may not import ``name``: torch and the executor's modules only in the
    one that flies it; outside the labeller only `INSTRUCTIONS_MAY_IMPORT` and that file's own list."""
    top = name.split(".")[0]
    flying = file_name in LABELLER_FLYING_MAY_IMPORT
    if top == "torch" or top == "labeller":
        return not flying and (top == "torch" or _of_executor(name))
    allowed = INSTRUCTIONS_MAY_IMPORT | LABELLER_FLYING_MAY_IMPORT.get(file_name, set())
    if top not in _groups() | {DATA_PLANE}:     # a library
        return False
    module = top if top in allowed else ".".join(name.split(".")[:2])
    return module not in allowed


def test_the_instructions_package_sits_below_the_models():
    for path in INSTRUCTIONS.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        for name in _imported_names(path):
            assert not _labeller_refused(path.name, name), f"{rel} imports {name}"
    # the rule refuses what it must
    assert _labeller_refused("artefact.py", "autopilot.closed_loop") and _labeller_refused("artefact.py", "labeller.flights")
    assert _labeller_refused("artefact.py", "torch") and _labeller_refused("artefact.py", "executor.single")
    assert _labeller_refused("flights.py", "autopilot.replay") and _labeller_refused("artefact.py", "autopilot")
    assert _labeller_refused("flights.py", "repo_layout") and not _labeller_refused("flights.py", "torch")
    assert _labeller_refused("artefact.py", "flight_series.series") and _labeller_refused("read.py", "flight_series")
    assert not _labeller_refused("signals.py", "flight_series.channels") and not _labeller_refused("flights.py", "flight_series.series")
    assert not _labeller_refused("artefact.py", "labeller.read") and not _labeller_refused("artefact.py", "vocabulary.words")


#: What the packages moved down into `simulation/` may import from outside it (the user, 2026-11-11: the shared
#: environment imports nothing outside it), by package (none since architecture step 2.3).
SIMULATION_OUTSIDE_IMPORTS = {"vocabulary": set(), "executor": set(), "dynamics": set(), "judge": set(),
                              "landing_judge": set(), "traffic_scene": set()}
#: The third-party libraries the shared environment computes with (the vocabulary only with numpy: it is torch-free).
SIMULATION_LIBRARIES = {"vocabulary": {"numpy"}, "executor": {"numpy", "torch"}, "dynamics": {"numpy", "torch"},
                        "judge": {"numpy"}, "landing_judge": {"numpy"}, "traffic_scene": {"numpy"}}
#: The order inside the shared environment, between the packages moved down (`MOVED_DOWN`), by package or by module:
#: the language and the dynamics below the executor, as before the move (`INSTRUCTIONS_MAY_IMPORT`,
#: `AUTOPILOT_MAY_IMPORT`); the landing judge above the executor and the judge's core, which reads neither (architecture
#: review 2.4: the landing judge in `judge/` made judge ⇄ executor and judge ⇄ vocabulary cycles); of the judge's core,
#: the language reads the thresholds (the assessment context) and the executor's C++ header the speed gate's
#: constants; the scene (`traffic_scene`, not moved down) imports none of them.
SIMULATION_MAY_IMPORT_MOVED = {"vocabulary": {"io_utils", "judge.thresholds"}, "dynamics": {"io_utils"},
                               "executor": {"vocabulary", "dynamics", "io_utils", "judge.speed_gate"},
                               "judge": {"io_utils"},
                               "landing_judge": {"vocabulary", "executor", "dynamics", "judge", "io_utils"},
                               "traffic_scene": set()}


def _refused_moved_down(name: str, package: str) -> bool:
    """Whether ``package`` (moved down) may not import the module ``name`` of another package moved down."""
    if name.split(".")[0] not in MOVED_DOWN - {package}:
        return False
    return not any(name == item or name.startswith(item + ".") for item in SIMULATION_MAY_IMPORT_MOVED[package])


def _outside_simulation(name: str, libraries: set[str]) -> bool:
    """Whether the absolute module ``name`` is neither in `simulation/`, the standard library nor one of ``libraries``."""
    top = name.split(".")[0]
    in_simulation = (SIMULATION / top).is_dir() or (SIMULATION / f"{top}.py").is_file()
    return not (in_simulation or top in sys.stdlib_module_names or top in libraries)


def test_the_moved_down_packages_import_nothing_outside_the_simulation():
    """The user (2026-11-11): the shared environment imports nothing outside `simulation/`; the vocabulary is
    torch-free (the language sits below every model)."""
    for package, allowed in SIMULATION_OUTSIDE_IMPORTS.items():
        # the code only: a package's tests import pytest
        module = SIMULATION / f"{package}.py"                         # a module directly in the lane, or a package
        files = [module] if module.is_file() else [
            path for path in (SIMULATION / package).rglob("*.py") if not {"build", "tests"} & set(path.parts)]
        assert files, f"the {package} package is empty; this test would pass vacuously"
        for path in files:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            names = [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
            names += [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level == 0]
            outside = sorted(n for n in names if _outside_simulation(n, SIMULATION_LIBRARIES[package]) and n not in allowed)
            assert not outside, f"{path.relative_to(REPO_ROOT)} imports {outside}"
            above = sorted(n for n in names if _refused_moved_down(n, package))
            assert not above, f"{path.relative_to(REPO_ROOT)} imports {above}"
    assert _outside_simulation("torch", {"numpy"}) and not _outside_simulation("torch", {"torch"})
    assert _outside_simulation("labeller.artefact", {"numpy"})
    assert _refused_moved_down("dynamics.inverse", "vocabulary") and _refused_moved_down("executor.plant", "dynamics")
    assert not _refused_moved_down("vocabulary.words", "executor") and not _refused_moved_down("io_utils", "dynamics")
    assert _refused_moved_down("landing_judge", "vocabulary") and not _refused_moved_down("judge.thresholds", "vocabulary")
    assert _refused_moved_down("executor.frame", "judge") and _refused_moved_down("vocabulary.airport", "judge")
    assert not _refused_moved_down("executor.frame", "landing_judge")
    assert not _outside_simulation("vocabulary.words", set()) and not _outside_simulation("geokit", set())


#: The shared multi-aircraft scene (`simulation/traffic_scene/`, repository root) by the two-tier package that reads it: the scene's
#: clock (the day split, the row grid; the packages of `simulation/` the row grid only) for every layer; its judge (the separation rules and the runway schedule) for the
#: post-training and the multi-aircraft control only — the language, the executor and the prior know no other aircraft
#: (the exceptions: the speed mask that post-training applies, `simulation/vocabulary/masks/speed.py`, and the separation
#: mask that replaces it, `simulation/vocabulary/masks/separation.py`).
#: (The scene moved out of `data.day_split`, `inference.separation`, `inference.runway_schedule`; code review §6.4.)
#: The scene's packages: `simulation/traffic_scene/` (its clock, judge and geometry) and `data_pipe/scenes/` (the day
#: split and the held-out deals, moved there in architecture step 2, 2026-11-11).
SCENE_PACKAGES = (SIMULATION / "traffic_scene", REPO_ROOT / "data_pipe" / "scenes")
TRAFFIC_SCENE_CLOCK = {"scenes.day_split", "scenes.held_out_split", "traffic_scene.grid"}
#: The clock a package of `simulation/` may read: the row grid alone (the day split is the data lane's).
TRAFFIC_SCENE_CLOCK_SIMULATION = {"traffic_scene.grid"}
TRAFFIC_SCENE_JUDGE = {"traffic_scene.separation", "traffic_scene.runway_schedule", "traffic_scene.judge_rules"}
#: an aircraft against a runway and established on its final, the geometry the optimizer's judge reads too
TRAFFIC_SCENE_FINAL = {"traffic_scene.final"}
#: By directory or file (a file's entry wins over its directory's): the package's layers and the two-tier packages moved
#: down into `simulation/` or out into the data lane (architecture step 2), the language with the instructions (now the
#: labeller), the executor's flying part, its landing judge and the labeller's flying modules with `autopilot/`.
TRAFFIC_SCENE_MAY_IMPORT = {
    INSTRUCTIONS: TRAFFIC_SCENE_CLOCK | TRAFFIC_SCENE_FINAL,
    INSTRUCTIONS / "flights.py": TRAFFIC_SCENE_CLOCK,
    SIMULATION / "vocabulary": TRAFFIC_SCENE_CLOCK_SIMULATION | TRAFFIC_SCENE_FINAL,
    # the caller's speed mask, the vocabulary's one module that reads other aircraft: moved here from `post/` (the user,
    # 2026-11-14), it reads the judge's rules (the aircraft next ahead and the distance required) as `post/` did
    SIMULATION / "vocabulary" / "masks" / "speed.py": TRAFFIC_SCENE_JUDGE,
    # the separation mask that replaces it (D310, the user 2026-11-16): the judge's rules on predicted positions, and
    # the established rule's constants, which its C++ judge reads (`traffic_scene.final`, as the vocabulary may)
    SIMULATION / "vocabulary" / "masks" / "separation.py": TRAFFIC_SCENE_JUDGE | TRAFFIC_SCENE_FINAL,
    TS_DIR / "autopilot": TRAFFIC_SCENE_CLOCK,
    SIMULATION / "executor": TRAFFIC_SCENE_CLOCK_SIMULATION,
    SIMULATION / "judge": TRAFFIC_SCENE_CLOCK_SIMULATION,
    TS_DIR / "prior": TRAFFIC_SCENE_CLOCK,
    TS_DIR / "post": TRAFFIC_SCENE_CLOCK | TRAFFIC_SCENE_JUDGE | TRAFFIC_SCENE_FINAL,
    TS_DIR / "multi": TRAFFIC_SCENE_CLOCK | TRAFFIC_SCENE_JUDGE,
}


def test_the_two_tier_packages_read_the_traffic_scene_by_their_layer():
    scene = {f"{d.name}.{p.stem}" for d in SCENE_PACKAGES for p in d.glob("*.py") if p.stem != "__init__"}
    assert set().union(*TRAFFIC_SCENE_MAY_IMPORT.values()) <= scene, "an entry names no module of the scene's packages"
    assert all(path.exists() for path in TRAFFIC_SCENE_MAY_IMPORT), "an entry names a path that does not exist"
    reached = set()
    for directory, allowed in TRAFFIC_SCENE_MAY_IMPORT.items():
        for path in (directory.rglob("*.py") if directory.is_dir() else [directory]):
            if "__pycache__" in path.parts or "build" in path.parts:
                continue
            if path != directory and path in TRAFFIC_SCENE_MAY_IMPORT:
                continue                                    # the file's own entry rules it
            for name in _imported_names(path):
                if name.split(".")[0] not in {d.name for d in SCENE_PACKAGES}:
                    continue
                module = ".".join(name.split(".")[:2])
                reached.add(module)
                assert module in allowed, f"{path.relative_to(REPO_ROOT)} imports {name}"
    assert TRAFFIC_SCENE_JUDGE <= reached, "no two-tier package reads the judge; this test would pass vacuously"


def test_only_the_runners_the_executor_and_the_prior_reach_the_instructions_package():
    """The instruction language is consumed by the runners, the executor (`autopilot/`), which flies its words, and the
    prior (`prior/`), which learns to say them (outline §1). The position-only baselines (`baselines/`) read the
    artefact's signals schema only (`test_the_baselines_read_only_positions_and_the_vendored_models`)."""
    for path in _module_files():
        rel = path.relative_to(TS_DIR).as_posix()
        if any(name.split(".")[0] in ("labeller", "vocabulary") for name in _imported_names(path)):
            # `diagnostics/`: one-off measurements, above the packages like the runners (the user 2026-11-21)
            assert rel.startswith(("experiments/", "diagnostics/", "campaign/", "autopilot/", "prior/", "post/",
                                   "multi/", "baselines/")), \
                f"{rel} imports the instructions package"


AUTOPILOT = TS_DIR / "autopilot"
#: The executor sits above the instruction language and the shared dynamics and below the prior and
#: the closed loop (framework document §2): it flies words through the control path's rollout, so
#: inside the package it reads only these (a module, or a whole group ending in ``.``) — never a
#: model, the training plane, a runner, a prediction path's own package or a layer above it. The traffic windows'
#: rule of who may be commanded (`traffic_windows.commandable`) names the reasons an airframe is not flown; the start
#: moves a window's start as the traffic windows define the move (`traffic_windows.motion`).
AUTOPILOT_MAY_IMPORT = ("autopilot.", "labeller.", "vocabulary.", "executor.", "dynamics.", "judge.", "landing_judge",
                        "io_utils", "repo_layout", "traffic_windows.commandable",
                        "traffic_windows.motion")


def test_the_executor_flies_through_the_shared_dynamics_only():
    groups = _groups() | {"traffic_windows"}
    for path in AUTOPILOT.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(TS_DIR).as_posix()
        for name in _imported_names(path):
            if name.split(".")[0] not in groups or name == "autopilot":
                continue
            allowed = any((name == item[:-1] or name.startswith(item)) if item.endswith(".") else
                          (name == item or name.startswith(item + ".")) for item in AUTOPILOT_MAY_IMPORT)
            assert allowed, f"{rel} imports {name}"


def test_only_the_runners_reach_the_executor_for_now():
    for path in _module_files():
        if path.is_relative_to(AUTOPILOT):
            continue
        rel = path.relative_to(TS_DIR).as_posix()
        if any(_of_executor(name) for name in _imported_names(path)):
            assert rel.startswith(("experiments/", "campaign/")), f"{rel} imports the executor"


# D81: that the executor's laws read no vertical path is checked by behaviour, where the executor's check runs
# (`autopilot.conformance`, the way ``moved``; `tests/test_autopilot.py`), not by a scan of names here.


PRIOR = TS_DIR / "prior"
#: The prior sits on the instruction language (outline §1, prior design §1): inside the package it reads the words, the
#: grammar, the artefact and the candidates' geometry (`simulation/vocabulary/`, `data_pipe/labeller/`), the day split the artefact was dealt by, the
#: plain utilities and itself — never the executor or the judge (`autopilot/`: only the runners join the two), a model of
#: the prediction paths, the training plane or a runner. The motion of a row is the traffic windows' one definition
#: (`traffic_windows.motion`).
PRIOR_MAY_IMPORT = ("prior.", "labeller.", "vocabulary.", "io_utils", "repo_layout", "traffic_windows.motion")


def test_the_prior_reads_only_the_instruction_language():
    groups = _groups() | {"traffic_windows"}
    files = [path for path in PRIOR.rglob("*.py") if "__pycache__" not in path.parts]
    assert files, "the prior package is empty; this test would pass vacuously"
    for path in files:
        rel = path.relative_to(TS_DIR).as_posix()
        for name in _imported_names(path):
            if name.split(".")[0] not in groups or name == "prior":
                continue
            allowed = any((name == item[:-1] or name.startswith(item)) if item.endswith(".") else
                          (name == item or name.startswith(item + ".")) for item in PRIOR_MAY_IMPORT)
            assert allowed, f"{rel} imports {name}"


def test_only_the_runners_and_the_post_training_reach_the_prior():
    """The labeller and `autopilot/` import no model package (their own tests above); nothing else but a runner and
    the post-training (`post/`, through prior §7 only: its own test below) imports the prior."""
    for path in _module_files():
        if path.is_relative_to(PRIOR):
            continue
        rel = path.relative_to(TS_DIR).as_posix()
        if any(name.split(".")[0] == "prior" for name in _imported_names(path)):
            assert rel.startswith(("experiments/", "campaign/", "post/", "multi/")), f"{rel} imports the prior"


#: What the runners of the prior may take from `autopilot/` (vocabulary §6 items 3, 5, 6; D67, D69; prior §12 B4): the
#: modules of the executor, the single flight, the start of a closed loop and the judge, whole; and of the closed-loop
#: reading only the check that its sentences may be read.
PRIOR_RUNNER_AUTOPILOT_MODULES = {"executor.executor", "executor.single", "autopilot.start", "landing_judge"}
#: The executor's packages: `autopilot/` (the start, the closed loop) and `simulation/executor/`; and its landing judge
#: (`simulation/landing_judge.py`, `LANDING_JUDGE`). The rest of `judge` (the evaluation's core) is not the executor.
EXECUTOR_PACKAGES = ("autopilot", "executor")
LANDING_JUDGE = "landing_judge"
#: The executor's modules outside its packages: the landing judge, and the labeller's module that flies it (it was
#: `autopilot/` before architecture step 2.5; the closed-loop reading went back to `autopilot/`, review 2.3).
EXECUTOR_MODULES = (LANDING_JUDGE, "labeller.flights")


def _of_executor(module: str) -> bool:
    """Whether the package-relative module name ``module`` (an imported module, or ``module.name``) is the executor's."""
    return module.split(".")[0] in EXECUTOR_PACKAGES or any(module == m or module.startswith(m + ".")
                                                            for m in EXECUTOR_MODULES)


#: Single names of the executor's modules the runners may import (executor §7): the closed-loop opener and its checks
#: (`require_conforming_closed_loop`: a campaign's start only, `campaign_train`); an aircraft's approach-speed
#: window, which the speed masks and the separation mask read, and the true airspeed of an indicated one.
PRIOR_RUNNER_AUTOPILOT_NAMES = {"autopilot.closed_loop": {"open_closed_loop", "require_conforming_closed_loop"},
                                "executor.speed": {"ApproachWindow", "tas_mps"},
                                "executor.in_wind": {"FlightWinds"}, "executor.variation": {"VariationSetting"}}


def _autopilot_imports_refused(source: str) -> list[str]:
    """Each import of ``source`` that takes from `autopilot/` what `PRIOR_RUNNER_AUTOPILOT_*` does not list, by the
    names it imports."""
    refused = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            module = _package_relative(node.module)
            for alias in node.names:
                if not (_of_executor(module) or _of_executor(f"{module}.{alias.name}")):
                    continue
                if module in PRIOR_RUNNER_AUTOPILOT_MODULES:
                    continue
                if f"{module}.{alias.name}" in PRIOR_RUNNER_AUTOPILOT_MODULES:
                    continue
                if module in PRIOR_RUNNER_AUTOPILOT_NAMES and alias.name in PRIOR_RUNNER_AUTOPILOT_NAMES[module]:
                    continue
                refused.append(f"from {module} import {alias.name}")
        elif isinstance(node, ast.Import):
            for alias in node.names:
                module = _package_relative(alias.name)
                if _of_executor(module) and module not in PRIOR_RUNNER_AUTOPILOT_MODULES:
                    refused.append(f"import {module}")
    return refused


def test_the_prior_runners_take_from_autopilot_only_what_its_interface_lists():
    """Prior §12 B4 (D67, D69): a runner of the prior and its modules of `campaign/` import from `autopilot/` only the
    modules of vocabulary §6 items 5 and 6 and, of `autopilot/closed_loop.py`, only `open_closed_loop` —
    read by the names imported."""
    runners = sorted([*(TS_DIR / "experiments").glob("prior_*.py"), *(TS_DIR / "campaign").glob("prior_*.py"),
                      TS_DIR / "campaign" / "free_generation.py", TS_DIR / "campaign" / "speaking_loop.py"])
    assert runners, "no runner of the prior; this test would pass vacuously"
    for path in runners:
        refused = _autopilot_imports_refused(path.read_text(encoding="utf-8"))
        assert not refused, f"{path.name}: {refused}"
    assert not _autopilot_imports_refused("from ts_transformer.autopilot.closed_loop import open_closed_loop\n"
                                          "from ts_transformer.autopilot.start import anything\n"
                                          "from landing_judge import judge\n"
                                          "from judge.metrics import evaluate_record\n")
    assert _autopilot_imports_refused("from ts_transformer.autopilot.closed_loop import read\n"
                                      "from ts_transformer.autopilot.replay import Batch\n"
                                      "from labeller import flights\n"
                                      "from executor.plant import INTEGRATOR_DT_S\n"
                                      "import landing_judge.sub\n"
                                      "import ts_transformer.autopilot.closed_loop\n") == [
        "from autopilot.closed_loop import read", "from autopilot.replay import Batch", "from labeller import flights",
        "from executor.plant import INTEGRATOR_DT_S", "import landing_judge.sub",
        "import autopilot.closed_loop"]


POST = TS_DIR / "post"
#: The post-training (post-training §8 C0) reads the instruction language, the separation rules, the day split, the plain
#: utilities and itself — never the executor (`autopilot/`: the window loop and the runners join them), a model of the
#: prediction paths, the training plane or a runner; and of the prior only the names of prior §7 (`PRIOR_INTERFACE`).
POST_MAY_IMPORT = ("post.", "labeller.", "vocabulary.", "io_utils", "repo_layout")
#: Prior §7, the column "Code": the names stage C may import from `prior/` (in `post/` and in its runners); B9's names
#: (prior D96) and B10's (D105–D107: the function that opens a prior run, the motion of rows) as B9's log and B10's code
#: give them, where §7 still reads "new, B9/B10"; the round of D111 and D118–D122 (items 1 and 4: the identity as a readout
#: shows it, the one val read, the selection's cells); B13 (D128): `holds_claim` replaced by `holds_written_claim`, as
#: B13's code gives it where §7 still reads the old name; the claim of the val read itself (`claim_validation_read`,
#: `lock_val_read`, `settle_written_claim`), for C10's validation readout (user, 2026-10-06; §7 item 1 lists them);
#: the speaker's ways to read a front its copies hold once (`prior/cache`'s `COPIED`, `MERGED`, `FRONT_ATTENTIONS`), a
#: campaign's setting
#: of stage C and D (multi-aircraft control D190 (2), built by stage D under outline D184; §7 items 1 and 3).
#: A run's record and the settings it trained with (`run_config`, `trained_settings`), which a Training set of stage C or
#: D names for its base model (2026-11-14, frontend AV64; §7's checkpoint item).
#: Item 7's names are methods of `SpeakingLoop`, which no import shows.
#: The speaker's masks by column and the runway after a row's runway word (`ColumnMasks`, `runway_after`), which the
#: separation mask of the window loop reads (D310, the user 2026-11-16; prior §4).
PRIOR_INTERFACE = {
    "prior.checkpoint": {"load_checkpoint", "CHECKPOINT_SCHEMA", "open_prior", "OpenedPrior", "readable_identity",
                         "validation_claim", "written_claim", "holds_written_claim", "spend_validation_claim",
                         "CLAIM_SPENT_BY", "claim_validation_read", "lock_val_read", "settle_written_claim",
                         "open_val_read", "ValRead", "run_config", "trained_settings"},
    "prior.model": {"Prior"},
    "prior.cache": {"COPIED", "MERGED", "FRONT_ATTENTIONS"},
    "prior.inputs": {"state_inputs", "sentence_rows", "own_flight_key", "reads_wind"},
    "prior.loop": {"LoopRows"},
    "prior.source": {"ArtefactSource", "require_selection_of", "artefact_winds"},
    "prior.speaker": {"Speaker", "Position", "go_around_bound", "MOST_GO_AROUNDS", "NUMBERS_PER_ROW", "draw",
                      "Permitted", "ColumnMasks", "runway_after"},
    "prior.train": {"batch_nll", "masked_log_probability", "RecordMasks", "log_probability_under", "DRAWN_TERMS",
                    "decay_groups", "DECAY_ALL", "DECAY_SCOPES", "DECAY_WEIGHTS"},
    "prior.selection": {"require_rule", "kept", "left_out", "side", "SIDES", "REASONS", "CELL"},
    "prior.batch": {"collate", "RowTensors", "POSITION_COLUMNS"},
}


def test_every_name_of_the_prior_interface_exists():
    """A name `PRIOR_INTERFACE` lists is one its module has: a misspelt entry would let no import through and pass."""
    import importlib

    missing = [f"{module}.{name}" for module, names in PRIOR_INTERFACE.items()
               for name in names if not hasattr(importlib.import_module(f"ts_transformer.{module}"), name)]
    assert not missing, missing


def _prior_imports_refused(source: str) -> list[str]:
    """Each import of ``source`` that takes from `prior/` a name `PRIOR_INTERFACE` does not list, by the names imported
    (a whole module of `prior/` is never imported: its other names would come with it)."""
    refused = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and (node.module is None or _package_relative(node.module) == PACKAGE):
            # the package itself, absolute or relative (`from ts_transformer import prior`, `from .. import prior`)
            refused += [f"from {node.module or '.' * node.level} import prior" for a in node.names if a.name == "prior"]
        elif isinstance(node, ast.ImportFrom):
            module = _package_relative(node.module)
            if module.split(".")[0] != "prior":
                continue
            for alias in node.names:
                if alias.name not in PRIOR_INTERFACE.get(module, set()):
                    refused.append(f"from {module} import {alias.name}")
        elif isinstance(node, ast.Import):
            refused += [f"import {_package_relative(a.name)}" for a in node.names
                        if _package_relative(a.name).split(".")[0] == "prior"]
    return refused


def _post_runners() -> list[Path]:
    """The runners of stage C and the modules of `campaign/` they share (`STAGE_C_CAMPAIGN`; post-training §8 C0)."""
    return sorted([*(TS_DIR / "experiments").glob("post_*.py"),
                   *(TS_DIR / (name.replace(".", "/") + ".py") for name in STAGE_C_CAMPAIGN)])


def test_the_post_training_reads_only_its_layers():
    groups = _groups()
    files = [path for path in POST.rglob("*.py") if "__pycache__" not in path.parts]
    assert files, "the post-training package is empty; this test would pass vacuously"
    for path in files:
        rel = path.relative_to(TS_DIR).as_posix()
        for name in _imported_names(path):
            top = name.split(".")[0]
            if top not in groups or name == "post":
                continue
            if top == "prior":          # its names: the test below
                assert name != "prior" and ".".join(name.split(".")[:2]) in PRIOR_INTERFACE, f"{rel} imports {name}"
                continue
            allowed = any((name == item[:-1] or name.startswith(item)) if item.endswith(".") else
                          (name == item or name.startswith(item + ".")) for item in POST_MAY_IMPORT)
            assert allowed, f"{rel} imports {name}"


def test_stage_c_takes_from_the_prior_only_the_names_of_its_interface():
    """Post-training §8 C0 (prior D96 (6)): `post/` and the runners of stage C import from `prior/` only the names of
    prior §7 — read by the names imported."""
    files = [path for path in POST.rglob("*.py") if "__pycache__" not in path.parts] + _post_runners()
    assert _post_runners(), "no runner of stage C; this test would pass vacuously"
    for path in files:
        refused = _prior_imports_refused(path.read_text(encoding="utf-8"))
        assert not refused, f"{path.relative_to(TS_DIR)}: {refused}"
    assert _prior_imports_refused("from ts_transformer.prior.procedure import airport_finals\n")   # moved: labeller.procedure
    assert _prior_imports_refused("from ts_transformer.prior.inputs import Heard\n"
                                  "from ts_transformer.prior import speaker\n"
                                  "import ts_transformer.prior.model\n"
                                  "from ts_transformer import prior\n"
                                  "from .. import prior\n") == [
        "from prior.inputs import Heard", "from prior import speaker", "import prior.model",
        "from ts_transformer import prior", "from .. import prior"]


def test_only_the_runners_reach_the_post_training():
    for path in _module_files():
        if path.is_relative_to(POST):
            continue
        rel = path.relative_to(TS_DIR).as_posix()
        if any(name.split(".")[0] == "post" for name in _imported_names(path)):
            assert rel.startswith(("experiments/", "campaign/", "multi/")), f"{rel} imports the post-training"


#: Prior §7 item 7: the module of the step of a speaker's closed loop (D106), and the names stage C's runners take from
#: it; no other module of `experiments/` but stage C's own (`post_*`).
SPEAKING_LOOP = "campaign.speaking_loop"
#: Stage C's own modules of the campaign package (they were its `post_*` modules of `experiments/`, code review §6.1): the
#: window loop and its ends, one round of GRPO, the round of a campaign and its steps (`round_*`, code review §6.2), its
#: speakers in worker processes, its memory measure, the ceiling readout's parts that stage D's readout shares (code
#: review §6.1, M3), the command line both stages share and which commanded aircraft of a traffic window the model flies
#: (architecture plan step 4).
STAGE_C_CAMPAIGN = {"campaign.flyable", "campaign.window_loop", "campaign.window_result", "campaign.grpo_round",
                    "campaign.point_values", "campaign.round_loop", "campaign.record_fields", "campaign.round_settings",
                    "campaign.round_draw", "campaign.round_speak",
                    "campaign.round_pass", "campaign.round_readout", "campaign.speaker_workers",
                    "campaign.memory_measure", "campaign.ceiling", "campaign.arguments",
                    "campaign.hard_list", "campaign.taught_pass",
                    "campaign.window_training_export"}
SPEAKING_LOOP_NAMES = {"SpeakingLoop", "Generated", "flight_numbers"}
#: The Training export of stage A (A23, A36) and of stage B (B6), which stage C's export reuses (post-training C11): the
#: user's decision of 2026-10-05 lists them in vocabulary §6 and prior §7 (rows the designer writes,
#: `requests_from_c_to_designer.md`); by module, the names taken (a module imported whole: the module's own name).
TRAINING_EXPORT_NAMES = {
    "campaign.training_flights": {"crossing_payload", "last_state_cycle"},
    "campaign.training_sets": {"FORMATS", "ChangedFlight", "airport_head", "events", "runway_hae_minus_msl_m",
                               "flown_sentence", "split_flights"},
    "campaign.training_attitude": {"attitude_payload", "executor_attitude"},
    "campaign.training_procedure": {"procedure_text", "require_procedure", "write_procedure"},
}
#: The timers stage D's `multi_speed` (D181 (56)) times its parts with (first stage B's `model_speed`, D136, archived).
HOST_CLOCK_NAMES = {"campaign.host_clock": {"host_info", "synchroniser"}}


def _experiments_imports_refused(source: str, own: tuple[str, ...] = ("post_",)) -> list[str]:
    """Each import of ``source`` from `experiments/` or `campaign/` that is neither a stage C campaign module
    (`STAGE_C_CAMPAIGN`; ``own``: the prefixes of the stage's own campaign modules, `campaign.multi_*`), a name of prior
    §7 item 7's module, a name of the Training export (`TRAINING_EXPORT_NAMES`) nor of the host clock, by the names
    imported. No runner imports another runner (code review §6.1): of `experiments/`, only the Training export's names;
    a relative import is refused outright (a runner's imports are qualified, L1)."""
    refused = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.level:
            refused += [f"from {'.' * node.level}{node.module or ''} import {a.name}" for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            module = _package_relative(node.module)
            if module.split(".")[0] not in ("experiments", "campaign"):
                continue
            if module == "campaign":
                refused += [f"from campaign import {a.name}" for a in node.names
                            if f"campaign.{a.name}" not in STAGE_C_CAMPAIGN and not a.name.startswith(own)]
            elif module in STAGE_C_CAMPAIGN or (module.split(".")[0] == "campaign"
                                                and module.split(".")[1].startswith(own)):
                continue                       # stage C's campaign modules, and a stage's own (`campaign.multi_*`)
            elif module == "experiments":
                refused += [f"from experiments import {a.name}" for a in node.names]
            elif module in TRAINING_EXPORT_NAMES or module in HOST_CLOCK_NAMES:
                names = {**TRAINING_EXPORT_NAMES, **HOST_CLOCK_NAMES}[module]
                refused += [f"from {module} import {a.name}" for a in node.names if a.name not in names]
            elif module == SPEAKING_LOOP:
                refused += [f"from {module} import {a.name}" for a in node.names if a.name not in SPEAKING_LOOP_NAMES]
            else:
                refused += [f"from {module} import {a.name}" for a in node.names]
        elif isinstance(node, ast.Import):
            refused += [f"import {_package_relative(a.name)}" for a in node.names
                        if _package_relative(a.name).split(".")[0] == "experiments"
                        or (_package_relative(a.name).split(".")[0] == "campaign"
                            and _package_relative(a.name) not in STAGE_C_CAMPAIGN)]
    return refused


def test_the_stage_c_runners_take_from_experiments_only_the_shared_step_of_the_loop():
    """Post-training §8 C0 (prior §7 item 7, D106): the runners of stage C import from `experiments/` only stage C's own
    modules and, of the step of a speaker's closed loop, only the names that prior §7 item 7 gives."""
    for path in _post_runners():
        refused = _experiments_imports_refused(path.read_text(encoding="utf-8"))
        assert not refused, f"{path.name}: {refused}"
    assert not _experiments_imports_refused("from ts_transformer.campaign.speaking_loop import SpeakingLoop\n"
                                            "from ts_transformer.campaign.window_loop import WindowLoop\n")
    assert not _experiments_imports_refused("from ts_transformer.campaign.training_flights import last_state_cycle\n"
                                            "from ts_transformer.campaign.training_sets import split_flights\n")
    assert _experiments_imports_refused("from ts_transformer.campaign.speaking_loop import FIRST_ROWS\n"
                                        "from ts_transformer.experiments.prior_free_generation import speak\n"
                                        "from ts_transformer.campaign import training_flights\n"
                                        "from ts_transformer.experiments.training_export import main\n"
                                        "import ts_transformer.experiments.prior_train\n"
                                        "from .speaking_loop import FIRST_ROWS\n"
                                        "from . import prior_train\n") == [
        "from campaign.speaking_loop import FIRST_ROWS", "from experiments.prior_free_generation import speak",
        "from campaign import training_flights", "from experiments.training_export import main",
        "import experiments.prior_train", "from .speaking_loop import FIRST_ROWS", "from . import prior_train"]
    assert _experiments_imports_refused("from ts_transformer.experiments.campaign_ceiling import readout\n") == [
        "from experiments.campaign_ceiling import readout"]                  # no runner reads another runner (§6.1)


def test_the_stage_c_runners_take_from_autopilot_only_what_its_interface_lists():
    """Post-training §8 C0: the runners of stage C import from `autopilot/` only the names of vocabulary §6 (the same
    list as the prior's runners: items 5 and 6, and the closed-loop check)."""
    for path in _post_runners():
        refused = _autopilot_imports_refused(path.read_text(encoding="utf-8"))
        assert not refused, f"{path.name}: {refused}"


#: D73 (no code fingerprint): the trees where a check of the labeller, the executor or the closed loop runs, and the
#: package's own helpers they import.
NO_CODE_DIGEST_TREES = ("autopilot", "prior", "post", "multi", "campaign", "experiments")
NO_CODE_DIGEST_FILES = ("repo_layout.py",)
#: The shared environment's trees and helpers the same checks run in (architecture step 2, 2026-11-11).
NO_CODE_DIGEST_SIMULATION = ("vocabulary", "executor", "dynamics", "judge")
NO_CODE_DIGEST_SIMULATION_FILES = ("io_utils.py", "landing_judge.py")
#: Names of the retired code digests and their helpers, as identifiers or as text (a payload key is text).
CODE_DIGEST_NAMES = ("logic", "logic_sha256", "executor_source_files", "executor_source_sha256", "labeller_code_files",
                     "labeller_code_sha256", "closed_loop_code_sha256", "checker_sha256", "code_sha256",
                     "REACHED_MODULES", "UNHASHED_IMPORTS", "passed_path", "write_passed")
#: The modules that may locate themselves (``Path(__file__)`` for a root on ``sys.path`` or the repository's root) —
#: none of them reads a source file.
LOCATES_ITSELF = ("learning/ts_transformer/repo_layout.py", "simulation/executor/gen_cpp_constants.py",
                  "learning/ts_transformer/experiments/__main__.py",
                  "apps/aeroviz_backend/http_server.py", "apps/aeroviz_backend/paths.py", "apps/aeroviz_backend/solve/optimizer_job.py",
                  "apps/aeroviz_backend/solve/registry.py")


def _reads_code(node: ast.AST) -> bool:
    """Whether ``node`` can read Python source: `inspect` or `ast.unparse`, a module's ``__file__`` or ``__code__``,
    `importlib`'s ``find_spec`` (a module's file), or a ``.py`` name or glob."""
    if isinstance(node, ast.Attribute) and node.attr in ("getsource", "getsourcelines", "getsourcefile", "unparse",
                                                        "__file__", "__code__", "find_spec", "origin"):
        return True
    if isinstance(node, ast.Name) and node.id in ("__file__", "find_spec", "getsource"):
        return True
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        names = [alias.name for alias in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) else [])
        return any(name in ("inspect", "getsource", "unparse") for name in names if name)
    # a glob of modules, or a bare path to one, handed to a call (a docstring or a message naming a script is neither)
    return isinstance(node, ast.Call) and any(
        isinstance(arg, ast.Constant) and isinstance(arg.value, str)
        and ("*.py" in arg.value or re.fullmatch(r"[\w./-]+\.py", arg.value) is not None) for arg in node.args)


def _code_digest_findings(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    relative = path.relative_to(REPO_ROOT).as_posix()
    found = [] if relative in LOCATES_ITSELF else [f"line {n.lineno}: reads code" for n in ast.walk(tree)
                                                   if _reads_code(n) and hasattr(n, "lineno")]
    for n in ast.walk(tree):
        name = (n.id if isinstance(n, ast.Name) else n.attr if isinstance(n, ast.Attribute)
                else n.name if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.alias)) else None)
        if name in CODE_DIGEST_NAMES:
            found.append(f"line {n.lineno}: names {name}")
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in CODE_DIGEST_NAMES:
            found.append(f"line {n.lineno}: the text {n.value!r}")
    return sorted(set(found))


def test_no_module_where_the_checks_run_computes_a_digest_of_code():
    """D73: the labeller, the executor and the closed loop are checked by what they do, every time; no module of
    the labeller, `autopilot/`, `prior/`, the runners, the backend or the helpers they share reads Python source or
    names a code digest (as an identifier or as a payload's key)."""
    files = [path for tree in NO_CODE_DIGEST_TREES for path in sorted((TS_DIR / tree).rglob("*.py"))]
    files += [TS_DIR / name for name in NO_CODE_DIGEST_FILES] + sorted((REPO_ROOT / "apps" / "aeroviz_backend").rglob("*.py"))
    files += [path for tree in NO_CODE_DIGEST_SIMULATION for path in sorted((SIMULATION / tree).rglob("*.py"))]
    files += [SIMULATION / name for name in NO_CODE_DIGEST_SIMULATION_FILES] + sorted(INSTRUCTIONS.rglob("*.py"))
    files = [path for path in files if "tests" not in path.relative_to(REPO_ROOT).parts]
    assert any(path.parent.name == "executor" for path in files) and any(p.name == "io_utils.py" for p in files)
    offending = {path.relative_to(REPO_ROOT).as_posix(): found for path in files if (found := _code_digest_findings(path))}
    assert not offending, offending


def test_the_digest_scan_finds_every_way_of_reading_source(tmp_path):
    """Each way a module could digest its own code or another's is found; reading data is not."""
    shapes = ["import hashlib\nfrom pathlib import Path\nd = hashlib.sha256(Path(__file__).read_text().encode())\n",
              "with open(__file__) as f:\n    text = f.read()\n",
              "here = Path(__file__)\ntext = here.read_text()\n",
              "files = sorted(PACKAGE.glob('*.py'))\n",
              "import geokit\npath = geokit.__file__\n",
              "import importlib.util\norigin = importlib.util.find_spec('geokit').origin\n",
              "from inspect import getsource\n",
              "record = {'code_sha256': digest}\n",
              "from io_utils import logic\n"]
    for k, source in enumerate(shapes):
        (tmp_path / f"m{k}.py").write_text(source)
    found = {}
    for k in range(len(shapes)):
        path = tmp_path / f"m{k}.py"
        tree = ast.parse(path.read_text())
        found[k] = any(_reads_code(n) for n in ast.walk(tree)) or any(
            (isinstance(n, ast.Constant) and n.value in CODE_DIGEST_NAMES)
            or (isinstance(n, ast.alias) and n.name in CODE_DIGEST_NAMES) for n in ast.walk(tree))
    assert all(found.values()), found
    assert not any(_reads_code(n) for n in ast.walk(ast.parse("Path('data.json').read_text()\nx = 'learning/run_ts.py'\n")))


# ---- stage D, the multi-aircraft control (multi-aircraft control §10)
MULTI = TS_DIR / "multi"
#: What `multi/` may import: itself, the instruction language, and the separation judge's types and rules (as `post/`
#: does); `post/` and `prior/` through the names of their public interfaces only (below).
MULTI_MAY_IMPORT = ("multi.", "labeller.", "vocabulary.")
#: Post-training §9, the column "Code": the names stage D may import from `post/`, with the names that MC0 added (the
#: implementer's report gives them to the designer: `requests_from_d_to_designer.md`). The scene, the recorded flights,
#: the window kinds and the separation judge's inputs are the traffic windows' (`data_pipe/traffic_windows/`, a lower
#: lane, architecture step 4), which every package of the two-tier line may read.
POST_INTERFACE = {
    "post.window_census": {"census"},
    "post.edges": {"tokens", "TOKEN_FEATURES"},
    "post.conformance": {"require_conforming_edges",
                         "census_edges"},        # architecture review 4.5: the one path of a census's reference
    "post.reward": {"reward", "LANDED", "LOST_SEPARATION"},          # §9 item 6: the outcomes the reward scores
    "post.traffic_attention": {"TrafficConfig", "Traffic", "traffic_of", "TrafficTokens", "TrafficAttention",
                               "add_traffic_attention", "parameter_groups",
                               "add_beside",                                # D212: the joint module
                               "traffic_off"},             # campaign_test --switched-off: an ablation at reading time

    "post.branches": {"first_numbers", "Group", "Sentence", "samples", "CONTINUATIONS", "EQUAL", "GROUP_WEIGHTS",
                      "SPREAD",                                        # D221; multi-aircraft control D260's record
                      "TERM_VALUES", "tied_record",                    # the tied terms' record (the user 2026-11-24)
                      "EasyWindows",                                    # the easy windows' pull (the user 2026-12-30)
                      "row_shortfall", "gives_samples",                                # D325: the batch record of its measure
                      "SHORTFALL_SECONDS"},                            # the shortfall's unit (the user 2026-11-28)
    "post.loss": {"Samples", "data_term", "update_step",
                  "passes", "DATA_WEIGHT",                                     # D194 (1): `update_step`'s default
                  "KL_WEIGHT",                         # multi-aircraft control D297: `update_step`'s default
                  "LossParts",
                  "START_READ", "START_RECORDED", "START_SCORES"},  # the pass start's scores (the user 2026-11-28)
    "post.fault_census": {"STEPS_BEFORE_EVENT"},   # §9 item 13: a loss read beside a faulty point (D114), stage D's export
    "post.window_lists": {"identity_of"},                     # §9 item 13 (frontend D178 (6)): a window's identity
}


def _post_imports_refused(source: str) -> list[str]:
    """Each import of ``source`` that takes from `post/` a name `POST_INTERFACE` does not list (a whole module of
    `post/` is never imported)."""
    refused = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module and _package_relative(node.module).split(".")[0] == "post":
            module = _package_relative(node.module)
            refused += [f"from {module} import {a.name}" for a in node.names
                        if a.name not in POST_INTERFACE.get(module, set())]
        elif isinstance(node, ast.Import):
            refused += [f"import {_package_relative(a.name)}" for a in node.names
                        if _package_relative(a.name).split(".")[0] == "post"]
    return refused


def test_the_post_trainings_interface_names_exist():
    import importlib

    missing = [f"{module}.{name}" for module, names in POST_INTERFACE.items()
               for name in names if not hasattr(importlib.import_module(f"ts_transformer.{module}"), name)]
    assert not missing, missing


def test_the_multi_aircraft_control_reads_only_its_layers_and_the_interfaces():
    """Multi-aircraft control §10: `multi/` imports the labeller, the names of `post/` in post-training §9 and those
    of `prior/` in prior §7; neither `autopilot/` nor any runner."""
    groups = _groups()
    files = [path for path in MULTI.rglob("*.py") if "__pycache__" not in path.parts]
    assert files, "the multi-aircraft package is empty; this test would pass vacuously"
    for path in files:
        rel = path.relative_to(TS_DIR).as_posix()
        source = path.read_text(encoding="utf-8")
        assert not _post_imports_refused(source), f"{rel}: {_post_imports_refused(source)}"
        assert not _prior_imports_refused(source), f"{rel}: {_prior_imports_refused(source)}"
        for name in _imported_names(path):
            top = name.split(".")[0]
            if top not in groups or top in ("post", "prior") or name == "multi":
                continue
            allowed = any((name == item[:-1] or name.startswith(item)) if item.endswith(".") else
                          (name == item or name.startswith(item + ".")) for item in MULTI_MAY_IMPORT)
            assert allowed, f"{rel} imports {name}"
    assert _post_imports_refused("from ts_transformer.post.edges import tokens, edge_rows\n") == [
        "from post.edges import edge_rows"]


def test_only_the_runners_reach_the_multi_aircraft_control():
    """Multi-aircraft control §10: `post/` never imports `multi/`; nothing but its own package and a runner does."""
    for path in _module_files():
        if path.is_relative_to(MULTI):
            continue
        rel = path.relative_to(TS_DIR).as_posix()
        if any(name.split(".")[0] == "multi" for name in _imported_names(path)):
            assert rel.startswith(("experiments/", "diagnostics/", "campaign/")), \
                f"{rel} imports the multi-aircraft control"


def _multi_runners() -> list[Path]:
    """The runners of stage D, the runners of both stages C and D (`campaign_*`: they reach stage D's modules) and
    stage D's modules of `campaign/` (multi-aircraft control §10)."""
    return sorted([*(TS_DIR / "experiments").glob("multi_*.py"), *(TS_DIR / "experiments").glob("campaign_*.py"),
                   *(TS_DIR / "campaign").glob("multi_*.py")])


#: The prefixes of the campaign modules that are a stage D runner's own: stage C's and stage D's (`campaign.multi_*`).
#: The fixed window sets are the window layer's (`traffic_windows.fixed_sets`; architecture plan step 4.4).
STAGE_D_OWN = ("post_", "multi_")


def test_the_stage_d_runners_take_only_the_names_of_the_interfaces():
    """Multi-aircraft control §10: stage D's runners import from `autopilot/` only the names of vocabulary §6, from
    `prior/` only those of prior §7, from `post/` only those of post-training §9, from `campaign/` only stage C's modules,
    stage D's own (`STAGE_D_OWN`) and the shared step of the loop, and from `experiments/` no runner."""
    assert _multi_runners(), "no runner of stage D; this test would pass vacuously"
    for path in _multi_runners():
        source = path.read_text(encoding="utf-8")
        for refused in (_autopilot_imports_refused(source), _prior_imports_refused(source), _post_imports_refused(source),
                        _experiments_imports_refused(source, STAGE_D_OWN)):
            assert not refused, f"{path.name}: {refused}"
    assert _experiments_imports_refused("from ts_transformer.experiments.campaign_ceiling import main\n"
                                        "from ts_transformer.experiments import multi_profile\n", ("post_", "multi_")) == [
        "from experiments.campaign_ceiling import main", "from experiments import multi_profile"]   # no runner reads a runner
    assert _experiments_imports_refused("from ts_transformer.experiments.campaign_train import stage_d\n"
                                        "from ts_transformer.campaign.multi_round import stage_d\n"
                                        "from ts_transformer.campaign import multi_round\n") == [
        "from experiments.campaign_train import stage_d", "from campaign.multi_round import stage_d",
        "from campaign import multi_round"]                              # stage C's runners do not reach stage D's


# ---- the two-tier line reads the day split only (the user, 2026-10-12)
#: The two-tier line's packages and runners: stages A–D and their Training exports.
TWO_TIER_PACKAGES = ("autopilot", "prior", "post", "multi", "campaign")
TWO_TIER_RUNNER_PREFIXES = ("prior_", "post_", "multi_", "campaign_", "executor_", "instruction_", "window_")
TWO_TIER_RUNNERS = {"conformance", "closed_loop_start_check", "training_export"}
#: The import of the line that may reach the flight split; it deals no flight by it: the artefact's build counts the
#: sealed days' flights that the flight split also holds out (`signals.json`'s ``test_days``).
FLIGHT_SPLIT_EDGES = {("experiments.instruction_signals", "data.splits")}


def _module_name(path: Path) -> str:
    return ".".join(path.relative_to(TS_DIR).with_suffix("").parts).removesuffix(".__init__")


def _two_tier_roots() -> list[str]:
    roots = []
    for path in _module_files():
        name = _module_name(path)
        top, _, rest = name.partition(".")
        if top in TWO_TIER_PACKAGES or (top == "experiments" and (
                rest.startswith(TWO_TIER_RUNNER_PREFIXES) or rest in TWO_TIER_RUNNERS)):
            roots.append(name)
    return sorted(roots)


def test_the_two_tier_line_never_reaches_the_flight_split():
    """No module the two-tier line runs imports `data.splits` (the old ts line's split by flight), directly or
    through the modules it imports, except along `FLIGHT_SPLIT_EDGES`: the line deals flights by day only
    (`scenes.day_split`)."""
    files = {_module_name(path): path for path in _module_files()}
    labeller = {f"labeller.{path.stem}": path for path in INSTRUCTIONS.glob("*.py") if path.stem != "__init__"}
    windows = {f"traffic_windows.{path.stem}": path for path in TRAFFIC_WINDOWS.glob("*.py") if path.stem != "__init__"}
    files.update(labeller | windows)        # the labeller (architecture step 2.5) and the traffic windows (step 4)
    roots = _two_tier_roots() + sorted(labeller) + sorted(windows)
    assert "experiments.campaign_train" in roots and "traffic_windows.scene" in roots       # the roots are found
    seen, stack, reached = set(roots), list(roots), []
    while stack:
        name = stack.pop()
        for imported in _imported_names(files[name]):
            if (name, imported) in FLIGHT_SPLIT_EDGES:
                continue
            if imported == "data.splits":
                reached.append(name)
            if imported in files and imported not in seen:
                seen.add(imported)
                stack.append(imported)
    assert reached == [], f"the two-tier line reaches the flight split through {sorted(reached)}"


BASELINES = TS_DIR / "baselines"
#: The position-only baselines read the instruction artefact's positions and run the vendored models; they take no
#: module of the old one-tier line (its channels carry the fitted velocity, `baselines/__init__.py`) and no model of
#: the two-tier line.
BASELINES_MAY_IMPORT = ("baselines.", "backbone.vendor.", "labeller.signals", "vocabulary.signals", "io_utils")


#: Top-level packages the baselines never import: the velocity fit lives in `flight_scenarios`.
BASELINES_NEVER_IMPORT = ("flight_scenarios",)


def test_the_baselines_read_only_positions_and_the_vendored_models():
    groups = _groups()
    files = [path for path in BASELINES.rglob("*.py") if "__pycache__" not in path.parts]
    assert files, "the baselines package is empty; this test would pass vacuously"
    for path in files:
        rel = path.relative_to(TS_DIR).as_posix()
        for name in _imported_names(path):
            assert name.split(".")[0] not in BASELINES_NEVER_IMPORT, f"{rel} imports {name}"
            if name.split(".")[0] not in groups or name == "baselines":
                continue
            allowed = any((name == item[:-1] or name.startswith(item)) if item.endswith(".") else
                          (name == item or name.startswith(item + ".")) for item in BASELINES_MAY_IMPORT)
            assert allowed, f"{rel} imports {name}"


def test_only_the_baseline_runners_reach_the_baselines():
    for path in _module_files():
        if path.is_relative_to(BASELINES):
            continue
        rel = path.relative_to(TS_DIR).as_posix()
        if any(name.split(".")[0] == "baselines" for name in _imported_names(path)):
            assert rel.startswith("experiments/baseline_"), f"{rel} imports the baselines"
