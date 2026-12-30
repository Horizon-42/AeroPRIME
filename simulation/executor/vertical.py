"""The vertical law: the altitude value and the angle value in force (the altitude and angle words), as a path-angle
rate. No landing aim and no glidepath floor: "no level-off" flies its class's angle, and the instructions decide the
profile. Time comes only from the instructions, limits only from physics.

The instructions give a CLASS ANGLE ``γ_k`` (its magnitude: the angle word's nominal, the climb's nominal, ``γ_GA`` for
a climb while G is true, 0 for "level") and, unless "no level-off" is in force, a level T (a height above the airport
elevation E, flown at T + E MSL). The direction comes from T and the present height, the steepness from the angle word.
Climbing positive:

| words in force                  | the goal angle       |
|---------------------------------|----------------------|
| the angle word "level"          | 0 — T is not chased ("level" is said only at the first step, its T the present height rounded to the grid) |
| "no level-off" + descent k      | ``−γ_k``             |
| level T + a class               | ``−sign(h − T) γ_k`` |

THE RAMP. An angle word says the path angle a lead ``L_γ`` later. The altitude word said with it moves with it, so a new
altitude or angle word starts the clock: the goal is reached at ``t_heard + L_γ``, the change left spread over the time
left, ``γ_w = γ + (goal − γ) Δt / max(t_heard + L_γ − t, Δt)`` — at least one cycle, the shortest time the executor acts
in.

THE STOP. Toward a level the path angle is cut to the largest one the aircraft can still stop from before T,
at the physical limit: stopping a descent pulls to ``n_up = min(n_max, n_stall)``, stopping a climb pushes to ``n_min``.
The pull's path-angle rate is ``a = g (n_c cos φ̄ − cos γ) / V`` (a push's ``g (cos γ − n_min cos φ̄) / V``), reached
through the load factor's lag, which delays it by ``τ_n (n_c − n̂) / (n_c − cos γ / cos φ̄)`` (the asymptotic delay of a
first-order actuator stepped from n̂ to n_c), and by the cycle: the law decides once a cycle, so a stop it finds now
begins up to a cycle late — ``τ_d`` is the two together. Without the cycle the stop's gain near the level is that of a
loop whose time constant is under the cycle, and the hold rings (measured: ±2 m, ±2° without end; a sampled loop with
``τ_d < Δt`` has a root past −1). The height a stop from γ takes is then
``S(γ) = V τ_d sin γ + V (1 − cos γ) / a``, and ``S(γ_stop) = e'``, with e' the height left to T at the cycle's end,
solves in closed form: ``γ_stop = δ + asin((e' − B) / R)``, ``A = V τ_d``, ``B = V / a``, ``R = hypot(A, B)``,
``δ = atan2(B, A)``. The path angle flown toward T is ``min(|γ_w|, γ_stop)``.

A CLOSED-FORM APPROXIMATION of the stop, CONSERVATIVE every way it departs from the dynamics: the lag as a
pure delay (the actual stop ends sooner), constant V and φ̄ over the stop, and ``a`` and ``τ_d`` taken where they are
smallest over the stop — a pull's at γ = 0 (cos γ = 1: the rate shrinks as the descent flattens), a push's at the present
γ (it grows as the climb flattens). A test measures its departure from a forward integration of the lag model.

CAPTURED: a level whose stop has begun, or the angle word "level", is CAPTURED until a new altitude or angle word
arrives; then the goal is held — ``−sign(h − T) min(γ_k, γ_stop)`` — and the closed-loop reading of the instruction
labelling starts no angle correction (`closed_loop` reads ``captured``).

The inner loop flies ``γ̇* = (γ_target − γ) / Δt``; the inverse solves the load factor for it, within its
physical limits (`inverse.load`). No path-rate limit of its own.

THE GO-AROUND ANGLE. While G is true a climb word climbs at ``γ_GA = min(3°, max(1.885°, γ_T))``:
γ_T the steady climb angle at the thrust limit and the present airspeed, ``sin γ_T = (T_max − D) / (m g)``, D the drag
of the present state at load factor 1 (`go_around_angle_rad`, the dynamics' own polar). 1.885° is the minimum gradient
of a missed approach, 200 ft per NM (AIM 5-4-21 b); 3° the upper limit. "Go-around" itself changes no target: by grammar
rules 5 and 6 of the vocabulary "no level-off" is never in force while G is true, so a go-around climbs only toward a
level an altitude word said; the law refuses "no level-off" with G.

THE CODE IS C++ (`cpp/src/laws.cpp`, `Vertical`, `stop_angle`). This module keeps the go-around angle's limits, which
the C++ constants header is generated from (`gen_cpp_constants`).

Design: vocabulary.md §5.5 (D3, D5, D6, D9, D27, D28, D58).
"""

from __future__ import annotations

import math

from geokit import FT_M, NM_M

#: The published minimum missed-approach climb gradient, 200 ft per NM (AIM 5-4-21 b, repo docs/literature/go_around) —
#: a regulation value, not a measurement: the go-around angle's floor (module docstring).
GO_AROUND_MIN_RAD = math.atan(200.0 * FT_M / NM_M)
#: The go-around angle's upper limit.
GO_AROUND_MAX_RAD = math.radians(3.0)
