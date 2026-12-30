"""The flyability envelope (`dynamics.flyability.Envelope`), the one part of the module that live code reads
(`simulation/executor/inverse.py`). The closed-form inversion and its reports have no live caller; their tests were
deleted 2026-11-15 (they are in git history).
"""

from aircraft.aero_params import aero_params_for_aircraft
from aircraft.aircraft_sets import AIRCRAFT_PRESETS
from dynamics.flyability import Envelope

A320 = AIRCRAFT_PRESETS["A320"]
AERO = aero_params_for_aircraft(A320)


def test_envelope_reads_its_limits_from_the_aircraft_and_aero_params():
    envelope = Envelope.for_aircraft(A320, AERO)
    assert envelope.max_thrust_n == A320.engine.max_thrust_total_n
    # Cl_max comes from aero_params_for_aircraft, NOT from a simulator's hardcoded value: aero_params.py is the source
    # of truth for the stall model.
    assert envelope.cl_max == AERO.Cl_max
