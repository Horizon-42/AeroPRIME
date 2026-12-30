"""The conformance checks of the code on the formal artefacts that the campaigns read: the labeller, the executor, the
closed loop and the edge features, each by what it reads, flies and computes (`experiments/conformance.py`).

The runners do not run these checks (the user, 2026-11-16: a check of the code runs where the code is checked, not in
every run); they run here, by the `conformance` runner and at the start of a campaign. The test reads the live
artefacts and writes nothing. About a minute on one CPU.
"""

from __future__ import annotations

from ts_transformer.experiments import conformance
from ts_transformer.repo_layout import REPO_ROOT

POOLED = REPO_ROOT / "outputs/learning/POOLED"
#: The formal artefact, executor spec and census that the current campaigns read (stage D since 2026-11-01). A new
#: artefact, spec or census that a campaign reads replaces them here.
INSTRUCTIONS = POOLED / "instruction_language/v24_20261101"
EXECUTOR = POOLED / "executor/v31_20261101"
EDGES = POOLED / "post/windows_ifr_v24_20261101/conformance/edges.npz"


def test_the_code_conforms_on_the_formal_artefacts(capsys):
    passed = conformance.main(["--instructions", str(INSTRUCTIONS), "--executor", str(EXECUTOR), "--edges", str(EDGES)])
    shown = capsys.readouterr().out
    assert passed == 0, shown
    for part in ("labeller conforming", "executor conforming", "closed loop conforming", "edge features:"):
        assert part in shown


def _stand_ins(monkeypatch, *, labeller=True, executor=True, loop=True, edges=True, source=None):
    """Every check of the runner stood in for, passing or failing as asked; the checks run, in order, in the list."""
    from types import SimpleNamespace

    ran = []
    monkeypatch.setattr(conformance, "reference_artefact", lambda given: source or given)
    monkeypatch.setattr(conformance.labeller_conformance, "check", lambda d: ran.append(("labeller", d)) or
                        SimpleNamespace(flights=1, mismatches={} if labeller else {"a": ["b"]}, passed=labeller))
    monkeypatch.setattr(conformance.executor_conformance, "check", lambda e, d: ran.append(("executor", d)) or
                        SimpleNamespace(differences={}, passed=executor))
    monkeypatch.setattr(conformance.replay, "open_spec", lambda e, d: (None, {}, None))
    monkeypatch.setattr(conformance.closed_loop, "check", lambda d, p, w: ran.append(("closed loop", d)) or
                        SimpleNamespace(flights=1, largest_state_difference_m=0.0,
                                        mismatches={} if loop else {"a": ["b"]}, passed=loop))

    def edge_check(path):
        ran.append(("edges", path))
        if not edges:
            raise ValueError("a token differs")
        return SimpleNamespace(steps=1, tokens=1, max_difference=0.0)

    monkeypatch.setattr(conformance, "require_conforming_edges", edge_check)
    return ran


def test_the_runner_fails_on_any_check_and_reads_a_test_artefact_by_its_source(tmp_path, monkeypatch, capsys):
    """A campaign's start stops on the runner's exit code (`prior_plan.run_conformance`): any failing check gives 1;
    the closed loop is checked only when the artefact has closed-loop sentences and the checks before it pass; the edge
    features are checked whatever the others give; a test artefact is checked by its source's references."""
    artefact, source, edges = tmp_path / "artefact", tmp_path / "source", tmp_path / "edges.npz"
    (source / "closed_loop").mkdir(parents=True)
    argv = ["--instructions", str(artefact), "--executor", str(tmp_path / "spec"), "--edges", str(edges)]
    ran = _stand_ins(monkeypatch, source=source)
    assert conformance.main(argv) == 0
    assert ran == [("labeller", source), ("executor", source), ("closed loop", source), ("edges", edges)]
    for failing, skipped in (("labeller", {"executor", "closed loop"}), ("executor", {"closed loop"}),
                             ("loop", set()), ("edges", set())):
        ran = _stand_ins(monkeypatch, source=source, **{failing: False})
        assert conformance.main(argv) == 1, failing
        assert {name for name, _ in ran} == {"labeller", "executor", "closed loop", "edges"} - skipped, failing
        assert "NOT conforming" in capsys.readouterr().out
    ran = _stand_ins(monkeypatch)                                   # no closed-loop sentences: no closed-loop check
    assert conformance.main(["--instructions", str(artefact), "--executor", str(tmp_path / "spec")]) == 0
    assert [name for name, _ in ran] == ["labeller", "executor"]
