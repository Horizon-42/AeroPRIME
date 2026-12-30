"""The actuators of the point-mass plant: the one definition of their constants.

The plant has three first-order actuators, ``ȧ = (u − a) / τ``: the thrust as a fraction of the static installed
maximum, the bank angle and the load factor (the executor's C++ plant, ``casadi_lag_dynamics``).
The two-tier executor flies them (``ts_transformer.autopilot``, its spec writer ``experiments/executor_spec.py``), and
the trajectory optimizer solves on them (``optimization/collocation``). Both read the values here.

This module imports only the standard library, so a torch-free and a casadi-free reader can both use it.
"""

from __future__ import annotations

import math

#: The actuators, in the order of the commands and of every row that holds them.
ACTUATOR_NAMES = ("thrust_fraction", "bank_rad", "load_factor")

#: τ_x, τ_φ, τ_n, s: the actuators' first-order time constants, in the order of the commands (thrust fraction, bank,
#: load factor). ASSUMED, not identified (executor design §9.2: the control path's `TSConfig` defaults; the repository
#: holds no measured one and ADS-B carries no attitude; the acceptance runs over the literature's 1–3.5 s for the bank).
#: Thesis: τ_T, τ_μ, τ_n (design symbols.md).
THRUST_TIME_CONSTANT_S, BANK_TIME_CONSTANT_S, LOAD_TIME_CONSTANT_S = 1.5, 2.0, 0.8

#: The thrust command's box, as a fraction of the static installed maximum thrust. The floor is negative on purpose:
#: it stands for the drag of speed brakes, flaps and gear, which the clean polar does not hold.
MIN_THRUST_FRACTION = -0.2
MAX_THRUST_FRACTION = 1.0

#: The bank command's bound, ±45°: the optimizer's command box and the executor's (`executor.inverse`). Not a
#: flyability limit: what a flown track is judged flyable against is `evaluation.flyability` (architecture review 1.9).
MAX_BANK_RAD = math.pi / 4.0

#: The commanded load factor's band, g: the optimizer's command box (the user's decision of 2026-11-03: the executor's)
#: — this project's working numbers, not certified limits, and not the flyability judgement (`evaluation.flyability`).
LOAD_FACTOR_BAND = (0.5, 2.0)

#: p, deg/s: the largest rate the ACTUAL bank is rolled at (executor design §4.4, D2: the user's decision of 2026-10-11,
#: from the roll-rate sweep on the lag plant — 5°/s on top of the bank's lag left flights > 300 m off their path; the
#: procedure standards' 5°/s, FAA Order 8260.3G App. E Sec. 4 ¶6.a, is a design value for protected areas, repo
#: `docs/literature/roll_rate_and_turn_response/` §3.1–§3.2). The executor commands ``φ̂ + τ_φ ρ`` with ``|ρ| ≤ p``,
#: so a command is at most ``τ_φ · p`` from the actual bank.
#: Thesis: p, in rad/s (design symbols.md).
ROLL_RATE_DEG_S = 15.0
