"""The Solve optimizer's settings (`solve/optimizer_settings.py`): read whole at the request, refused by name, and the
keywords the optimizer library's solve functions take."""

from __future__ import annotations

import inspect

import pytest

from aeroviz_backend.http_errors import Refused
from aeroviz_backend.solve.optimizer_settings import read_settings

GOOD = {"fitting": "trapezoidal", "nSegPerPhase": 4, "stateSubsteps": None, "maxIterations": 500}


def test_a_page_s_settings_become_the_solve_keywords():
    assert read_settings(GOOD) == {"fitting": "trapezoidal", "n_seg_per_phase": 4, "state_substeps": None,
                                   "max_iterations": 500}
    assert read_settings({**GOOD, "stateSubsteps": 6})["state_substeps"] == 6


@pytest.mark.parametrize("settings, why", [
    ("hs", "must be an object"),
    ({k: v for k, v in GOOD.items() if k != "maxIterations"}, "exactly the fields"),
    ({**GOOD, "extra": 1}, "exactly the fields"),
    ({**GOOD, "fitting": "radau"}, "settings.fitting"),
    ({**GOOD, "fitting": ["hs"]}, "settings.fitting"),
    ({**GOOD, "nSegPerPhase": 0}, "settings.nSegPerPhase"),
    ({**GOOD, "nSegPerPhase": 2.5}, "settings.nSegPerPhase"),
    ({**GOOD, "stateSubsteps": True}, "settings.stateSubsteps"),
    ({**GOOD, "maxIterations": -3}, "settings.maxIterations"),
])
def test_anything_else_is_refused_by_name(settings, why):
    with pytest.raises(Refused, match=why):
        read_settings(settings)


def test_every_keyword_is_one_the_library_s_solves_take():
    import optimization.scenario_solve as ss

    keywords = set(read_settings(GOOD))
    for solve in (ss.solve_iaf, ss.iaf_optimizer):
        assert keywords <= set(inspect.signature(solve).parameters), solve.__name__

