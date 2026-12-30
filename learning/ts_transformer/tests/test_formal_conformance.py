"""The conformance checks of the code on the formal artefacts that the campaigns read: the labeller, the executor, the
closed loop and the edge features, each by what it reads, flies and computes (`experiments/conformance.py`).

The runners do not run these checks (the user, 2026-11-16: a check of the code runs where the code is checked, not in
every run); they run here, by the `conformance` runner and at the start of a campaign. The test reads the live
artefacts and writes nothing. About a minute on one CPU for each set.
"""

from __future__ import annotations

import pytest

from ts_transformer.experiments import conformance
from ts_transformer.repo_layout import REPO_ROOT
from ts_transformer.tests import support

POOLED = REPO_ROOT / "outputs/learning/POOLED"
#: The formal artefacts, executor specs and censuses that the current campaigns read: stage D's since 2026-11-01, and
#: the in-service relabel's (v28/v36, 2026-11-24: W8's air-referenced words with the in-service flying limits) with the
#: departures' census under `ifr-departures-v4` and its edge reference (`edges_v3.npz`, with each departure's first
#: turn; the v3 census's `edges_v2.npz` is read by no code since). A new artefact, spec or census that a campaign reads is added here; one that no campaign
#: reads any more is removed. v24's census holds only a post-edges-v1 reference, which no code reads.
FORMAL: dict[str, tuple[str, str, str | None]] = {
    # two-tier4's angle-word vocabulary (the relabel of 2026-12-07, stage B reads it) with v42 (v41's flags; its
    # reference judged with the ramp's tubes, the user 2026-12-07); no census of its windows yet
    "v33": ("instruction_language/v33_angle_20261207", "executor/v42_angle_20261207", None),
}


@pytest.mark.parametrize("formal", sorted(FORMAL))
def test_the_code_conforms_on_the_formal_artefacts(capsys, monkeypatch, formal):
    """The live airports' terrain grids are read, as a campaign reads them (`support.test_airports_have_no_terrain`
    takes them away from every other test): the executor's terrain contact is part of what the reference checks."""
    from labeller import artefact

    from ts_transformer.autopilot import closed_loop

    monkeypatch.setattr(artefact, "airport_terrain", support.LIVE_AIRPORT_TERRAIN)
    monkeypatch.setattr(closed_loop, "airport_finals", support.LIVE_AIRPORT_FINALS)
    instructions, executor, edges = FORMAL[formal]
    argv = ["--instructions", str(POOLED / instructions), "--executor", str(POOLED / executor)]
    passed = conformance.main(argv + ([] if edges is None else ["--edges", str(POOLED / edges)]))
    shown = capsys.readouterr().out
    assert passed == 0, shown
    for part in ("labeller conforming", "executor conforming", "closed loop conforming",
                 *(() if edges is None else ("edge features:",))):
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
