"""Recover the controls a known trajectory was flown with: :func:`actual_controls`, the controls the aircraft was
flying at each sample, inverted from its states through the forward RHS's own basis (the Training view's attitude
reads it, ``campaign/training_attitude.py``). Everything here is numpy.
"""

from __future__ import annotations

import numpy as np

from aerodynamic_model.torch_dynamics import (
    GRAVITY_MPS2,
    ISA_DENSITY_EXPONENT,
    ISA_LAPSE_K_PER_M,
    ISA_RHO0_KG_M3,
    ISA_T0_K,
)
from geokit import WGS84_A, WGS84_E2

STATE_COLUMNS = ("latitude", "longitude", "altitude", "V", "psi", "gamma", "mass")


#: The fewest observed states an inversion differentiates (a second-order difference).
MINIMUM_INVERSE_STATES = 3


def _drag_force(
    altitude_m: np.ndarray,
    speed_mps: np.ndarray,
    mass_kg: np.ndarray,
    load_factor: np.ndarray,
    aero_params: np.ndarray,
) -> np.ndarray:
    """Numpy twin of ``torch_dynamics.aerodynamic_coefficients`` drag, stall included."""
    area, cl_max, cd0, induced_k, stall_threshold, k_stall = aero_params
    temperature = ISA_T0_K - ISA_LAPSE_K_PER_M * altitude_m
    density = ISA_RHO0_KG_M3 * (temperature / ISA_T0_K) ** ISA_DENSITY_EXPONENT
    cl_required = (
        load_factor
        * mass_kg
        * GRAVITY_MPS2
        / (0.5 * density * area * np.square(speed_mps))
    )
    ratio = cl_required / cl_max
    cl = np.minimum(cl_required, cl_max)
    transition = np.clip(
        (np.minimum(ratio, 1.0) - stall_threshold) / (1.0 - stall_threshold), 0.0, 1.0
    )
    stall_drag = np.where(
        ratio > stall_threshold, np.square(transition) * (3.0 - 2.0 * transition) * k_stall, 0.0
    )
    cd = cd0 + induced_k * np.square(cl) + stall_drag
    return 0.5 * density * np.square(speed_mps) * cd * area


def _transport_rate(states: np.ndarray) -> np.ndarray:
    """Return ``omega_transport x v`` in local ENU. Never optional.

    The inverse recovers a force from a ``v_dot`` expressed in a LOCAL ENU frame, and a
    trajectory that follows a curved earth carries ``omega x v`` in that frame whatever the
    forward integrator does internally (a re-anchored geodetic RK4 rollout inverted 50x more accurately with it than
    without).

    It is small — of order ``v^2/R``, ~1.6e-3 m/s^2 at 100 m/s, i.e. 1.6e-4 g, and 0.03 % of
    the inverted bank RMS on KRDU — but including it is what makes this the exact algebraic
    inverse rather than a close one.

    It depends only on the STATE (latitude, altitude, velocity), never on the frame origin.
    It used to be gated on ``frame_params is not None``, whose values were never read: the
    argument was a flag wearing a data parameter's clothes, and every caller that forgot it
    silently got a different quantity — which is what happened to the scoring scripts while
    the training target was correct. There is no correct "off" setting, so there is no
    longer a way to ask for one.
    """
    latitude, _lon, altitude, speed, psi, gamma, _mass = states.T
    cos_gamma = np.cos(gamma)
    velocity = np.column_stack(
        (
            speed * cos_gamma * np.cos(psi),
            speed * cos_gamma * np.sin(psi),
            speed * np.sin(gamma),
        )
    )
    lat_rad = np.deg2rad(latitude)
    denominator = 1.0 - WGS84_E2 * np.square(np.sin(lat_rad))
    radius_n = WGS84_A / np.sqrt(denominator)
    radius_m = WGS84_A * (1.0 - WGS84_E2) / denominator**1.5
    omega = np.column_stack(
        (
            -velocity[:, 1] / (radius_m + altitude),
            velocity[:, 0] / (radius_n + altitude),
            velocity[:, 0] * np.tan(lat_rad) / (radius_n + altitude),
        )
    )
    return np.cross(omega, velocity)


def actual_controls(
    states: np.ndarray,
    times_s: np.ndarray,
    *,
    aero_params: np.ndarray,
    max_thrust_n: float,
) -> np.ndarray:
    """Return the ``[M,3]`` controls ``(thrust fraction, bank, load factor)`` the aircraft was flying at each sample
    (`aerodynamic_model.actuators.ACTUATOR_NAMES`).

    ``states`` is ``[M,7] = (lat, lon, alt, V, psi, gamma, mass)``. The thrust is the one that, less the polar's drag
    at the recovered load factor, gives the measured specific force along the path, over ``max_thrust_n``. The result
    is NOT clipped — clipping is a bound decision the caller makes and reports, not something an inversion may do
    silently. These are the ACTUAL controls: for the lagged plant they are the actuator states, not the commands.
    """
    states = np.asarray(states, dtype=np.float64)
    times = np.asarray(times_s, dtype=np.float64)
    if states.ndim != 2 or states.shape[1] != len(STATE_COLUMNS):
        raise ValueError(f"states must be [M,{len(STATE_COLUMNS)}]")
    if times.shape != (len(states),) or len(times) < MINIMUM_INVERSE_STATES:
        raise ValueError(f"times must align with at least {MINIMUM_INVERSE_STATES} states")
    if not np.all(np.diff(times) > 0.0):
        raise ValueError("reference times must be strictly increasing")
    if np.asarray(aero_params).shape != (6,):
        raise ValueError("aero parameters must contain six values")
    altitude = states[:, 2]
    speed = np.maximum(states[:, 3], 1e-3)
    heading = np.unwrap(states[:, 4])
    gamma = states[:, 5]
    mass = states[:, 6]
    cos_gamma = np.cos(gamma)
    speed_rate = np.gradient(speed, times, edge_order=2)
    heading_rate = np.gradient(heading, times, edge_order=2)
    gamma_rate = np.gradient(gamma, times, edge_order=2)

    # Body-frame components of the specific force, exactly as the forward RHS composes it:
    # tangent -> speed rate, gamma-normal -> g(n cos mu - cos gamma), heading-normal ->
    # g n sin mu. The transport term is expressed in the same basis before inverting.
    transport = _transport_rate(states)
    tangent = np.column_stack(
        (cos_gamma * np.cos(heading), cos_gamma * np.sin(heading), np.sin(gamma))
    )
    gamma_normal = np.column_stack(
        (
            -np.sin(gamma) * np.cos(heading),
            -np.sin(gamma) * np.sin(heading),
            cos_gamma,
        )
    )
    heading_normal = np.column_stack(
        (-np.sin(heading), np.cos(heading), np.zeros_like(heading))
    )
    tangential = speed_rate + np.einsum("ij,ij->i", transport, tangent)
    vertical = (
        (gamma_rate * speed + np.einsum("ij,ij->i", transport, gamma_normal))
        / GRAVITY_MPS2
        + cos_gamma
    )
    lateral = (
        heading_rate * speed * cos_gamma
        + np.einsum("ij,ij->i", transport, heading_normal)
    ) / GRAVITY_MPS2

    load_factor = np.hypot(lateral, vertical)
    thrust_n = mass * (tangential + GRAVITY_MPS2 * np.sin(gamma)) + _drag_force(
        altitude, speed, mass, load_factor, np.asarray(aero_params))
    return np.column_stack((thrust_n / np.asarray(float(max_thrust_n)), np.arctan2(lateral, vertical), load_factor))
