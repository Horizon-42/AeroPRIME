"""The vertical law: the altitude word in force (a class and its position) as a path-angle rate
(notes/two_tier4_offset_stage_b_handover.zh.md §2.2). The word is a path angle (an angle class) or a level (a level
class, the exact height T above the airport elevation E; `Words`, THE TWO KINDS). No landing aim and no glidepath
floor: the instructions decide the profile. Time comes only from the instructions, limits only from physics.

THE ANGLE LAW (an angle class; the user, 2026-12-07: the change spread over the step after the word is heard). From
the ground path angle flown when the word is heard, the angle asked goes linearly to the angle said over one step Δ,
then holds it until a new altitude word — the one model of the masks and the corrector (`vocabulary.reach`, C++
`reach.hpp`: `ramp_height_m`). The masks keep the angle said within what the normal acceleration turns in one step
(`step_angles_deg`), so the ramp turns no faster than a / V. The angle is asked at the end of each control cycle.

THE CAPTURE (a level class; `laws.hpp`; the user, 2026-12-06). A level has no due time. Until the capture starts the
law flies the path angle that reaches T one step after the word is heard, solved again each cycle with the one model
(`reach.solve_angle_deg`: the path angle turns at the largest rate the normal acceleration allows, a / V, then holds
it), aimed at least `VERTICAL_AIM_S` (3 s) ahead — aimed at the due time alone, a 1 s aim on 2 s rows swung the
aircraft around a level it could not hold (2026-12-06) —, within the spec's flyable angles. The capture starts where
the vertical speed it asks toward T reaches v = √(a_c |T − h|); from then the law asks for the vertical speed
(T − h) / τ, τ = v / a_c at that cycle: levelled off from the capture acceleration a_c
(`ExecutorParams.capture_accel_mps2`, 0.05 g) and exponentially onto T, held after. The corrector's prediction, this
law and the judge's tube check read the same model; the executor's lag is its own (below).

THE GROUND AND THE AIR. The model and the angle it solves are over the ground (the ground speed, the ground path
angle). Under an air-referenced vocabulary the law flies the air path angle that gives that ground path angle at this
ground speed and airspeed: sin(γ_a) = G tan(γ_g) / V. With no wind the two are one.

THE LAG IS THE EXECUTOR'S OWN (the user, 2026-12-06: the model does not know it). The inner loop flies the path angle
to the angle solved through the load factor's lag τ: the load factor already in the lag is counted (where the path
angle goes if the load factor returns to the one that holds it), and the rest closes as exp(−t / `VERTICAL_SETTLE_S`)
(1 s) — no overshoot. Aimed at once (γ̇* = (γ_target − γ) / Δt), the 0.8 s lag made a limit cycle: the load factor
swung 0.5 a cycle and two flights 1e-13 m apart parted by 100 m. The inverse solves the load factor for the rate,
within its physical limits and the largest normal acceleration (`inverse.load`).

THE GO-AROUND. "Go-around" changes no target. While G is true and the aircraft is below the missed approach altitude M
of the runway in force (`VerticalPath.missed_altitude_m`, where the climb ends), it climbs out: the go-around's bank
limit holds (`ExecutorParams.go_around_bank_max_deg`, `flight.cpp` `go_around_climb`; the user, 2026-12-06 — the
target above by more than its class's tolerance, the rule before, almost never held under step targets: each lies one
step above the aircraft, about 20 m on 2 s rows, under every tolerance).

THE CODE IS C++ (`cpp/src/laws.cpp`, `Vertical`).

Design: vocabulary.md §5.5 (D3, D5, D6, D9, D27, D58); notes/two_tier4_offset_stage_b_handover.zh.md §2.2.
"""
