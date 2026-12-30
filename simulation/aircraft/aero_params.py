import math
from dataclasses import dataclass

from aerodynamic_model.common import GRAVITY_MPS2
from aerodynamic_model.isa import ISA_RHO0_KG_M3

from .aircraft_sets import Aircraft



#: An airframe's aero row, in the order every reader of a row takes it (the executor's plant and `executor.inputs.AeroRow`,
#: the casadi and torch dynamics, `dynamics.inverse`); `AeroParams.row` writes it (architecture review, 2026-11-20).
AERO_ROW_FIELDS = ("S", "Cl_max", "Cd0", "k", "stall_threshold", "k_stall")


@dataclass
class AeroParams:
    S: float
    Cl_max: float = 1.5
    Cd0: float = 0.02
    k: float = 0.04
    stall_threshold: float = 0.9
    k_stall: float = 0.1

    def row(self) -> list[float]:
        """The aero row, in `AERO_ROW_FIELDS`' order."""
        return [getattr(self, name) for name in AERO_ROW_FIELDS]


# Landing-configuration Cl_max for the A320 family, replacing the generic
# narrow-body bucket below. The calibration source is Airbus's own speed logic:
# on final in CONF FULL the FBW lowest selectable speed IS VLS = 1.23·Vs1g, and
# published VLS figures (≈128 kt CAS at 64 t for the A320) invert through this
# module's stall formula to Cl_max ≈ 2.9–3.0 — the slats + fowler-flap high-lift
# system genuinely outperforms the 737's. It was first measured through the
# evaluation speed gate (docs/apps/evaluation/BASELINE_SPEED_GATE_RESULTS.md §5: at 2.7
# the family's windows sat ~7 kt high). Since 2026-09-07 the gate anchors on the
# type's PUBLISHED approach speed and no longer reads this model; the value stays
# because the optimizer's velocity floor and the dynamics' stall branch still do,
# and 3.0 is the value that puts 1.23·Vs1g at the published VLS.
_A320_FAMILY = frozenset({"A318", "A319", "A320", "A321", "A19N", "A20N", "A21N"})
_A320_FAMILY_LANDING_CL_MAX = 3.0


def aero_params_for_aircraft(aircraft: Aircraft) -> AeroParams:
    """AeroParams for an aircraft with a landing-configuration maximum lift coefficient.

    The single source of truth for the stall model: the optimiser AND the
    replay (the executor's plant) must use the SAME ``Cl_max`` or an optimized
    trajectory will not replay consistently. The A320 family carries its own
    calibrated value (above); other types keep the mass-class buckets — heavier
    types reach a lower terminal Cl_max; 737-class flies ~2.7 with landing flaps.
    """
    if aircraft.code in _A320_FAMILY:
        cl_max = _A320_FAMILY_LANDING_CL_MAX
    elif aircraft.mass.max_takeoff_kg > 100_000.0:
        cl_max = 2.4
    elif aircraft.mass.max_takeoff_kg >= 30_000.0:   # e.g. 737, E-jets, CRJs
        cl_max = 2.7
    else:
        cl_max = 2.2
    return AeroParams(S=aircraft.geometry.wing_area_m2, Cl_max=cl_max)


def stall_speed_ms(
    mass_kg: float, *, wing_area_m2: float, cl_max: float, load_factor: float = 1.0
) -> float:
    """Stall speed of the project's stall model at load factor ``n`` (TAS, m/s).

    ``V_s(n) = sqrt(2 n m g / (rho0 S Cl_max))`` — the SINGLE definition: the speed at
    which the lift the manoeuvre demands, ``n m g``, needs the whole ``Cl_max``. The
    default ``n = 1`` is the 1-g level-flight stall speed the optimizer's velocity floor
    anchors on (and the analogue of the regulatory reference stall speed V_SR);
    evaluation's threshold speed gate passes the crossing load factor
    (``docs/apps/evaluation/THRESHOLD_SPEED_GATE.md`` §3.5). Both call this one function, so
    a solve admitted by the floor and the gate that judges it share one stall model by
    construction. ``cl_max`` is the LANDING-configuration value
    (:func:`aero_params_for_aircraft`).
    """
    # Sea-level ISA density on purpose although thresholds sit up to ~190 m: V here is TAS, the reference speeds it
    # is compared against are CAS, and at this fleet's threshold elevations they differ by <1 %.
    return math.sqrt(
        2.0 * load_factor * mass_kg * GRAVITY_MPS2
        / (ISA_RHO0_KG_M3 * wing_area_m2 * cl_max)
    )
