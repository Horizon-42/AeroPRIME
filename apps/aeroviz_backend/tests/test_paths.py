"""The backend imports ``aerodynamic_model`` as a package: one ``GeodeticState`` class, the optimizer kernel's."""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_the_backend_and_the_optimizer_share_one_geodetic_state_class():
    # A fresh interpreter: another test may have put simulation/aerodynamic_model/ on this process's path.
    probe = """
import sys
from aeroviz_backend import dynamics_comparison_backend, simulation_backend
import aerodynamic_model.common as common
from optimization import scenario_solve
assert {simulation_backend.GeodeticState,
        dynamics_comparison_backend.GeodeticState, scenario_solve.GeodeticState} == {common.GeodeticState}
flat = [name for name in ("common", "simulator", "simulator_simple", "geodetic_simulator", "coordinates_convertor")
        if name in sys.modules]
assert not flat, flat
assert str(common.__file__.rsplit("/", 1)[0]) not in sys.path
"""
    done = subprocess.run([sys.executable, "-c", probe], cwd=REPO_ROOT, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
