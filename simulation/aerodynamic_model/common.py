
from dataclasses import dataclass
import math
import numpy as np
from aerodynamic_model.isa import ISA_DENSITY_EXPONENT, ISA_LAPSE_K_PER_M, ISA_T0_K

#: Gravitational acceleration of the point-mass flight model (torch and envelope code read this one value).
GRAVITY_MPS2 = 9.81

@dataclass
class State:
    x: float
    y: float
    h: float
    V: float
    psi: float
    gamma: float
    m: float

@dataclass
class GeodeticState:
    latitude: float
    longitude: float
    altitude: float
    V: float
    psi: float
    gamma: float
    m: float

@dataclass
class Control:
    thrust: float
    bank_rad: float # roll angle / bank angle in radians, mu
    attack_rad: float # angle of attack in radians, alpha

@dataclass
class LoadFactorControl:
    thrust: float
    bank_rad: float # roll angle / bank angle in radians, mu
    load_factor: float # load factor, n

class Atmosphere:
    rho0: float = 1.225 # sea level density in kg/m^3
    H: float = 8500.0 # scale height in meters

    def __init__(self, rho0: float=1.225, H: float=8500.0):
        self.rho0 = rho0
        self.H = H
    
    def get_density(self, h: float) -> float:
        return self.rho0 * math.exp(-h / self.H)
    
    def get_ISA_temperature(self, h: float) -> float:
        """The simplified ISA temperature at ``h`` (MSL), K (`isa`'s constants)."""
        return ISA_T0_K - ISA_LAPSE_K_PER_M * h

    def get_ISA_density(self, h_atm: float) -> float:
        # must use h for atmospheric properties, not altitude above ground level
        T = self.get_ISA_temperature(h_atm)
        return self.rho0 * (T / ISA_T0_K) ** ISA_DENSITY_EXPONENT
    

def rk4_step(func, t, state_vec, control, atmosphere, dt):
    """
    Perform a single RK4 step for the given dynamics function.
    func: the dynamics function, should have signature func(t, state_vec, control, atmosphere)
    t: current time
    state_vec: current state vector as a numpy array
    control: current control input
    atmosphere: current atmospheric conditions
    dt: time step for integration"""
    y = np.asarray(state_vec, dtype=float)

    k1 = func(t, y, control, atmosphere)
    k2 = func(t + 0.5 * dt, y + 0.5 * dt * k1, control, atmosphere)
    k3 = func(t + 0.5 * dt, y + 0.5 * dt * k2, control, atmosphere)
    k4 = func(t + dt, y + dt * k3, control, atmosphere)

    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)