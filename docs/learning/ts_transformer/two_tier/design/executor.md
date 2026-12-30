# The executor (Tier 2) and the landing judge

**Summary.** The executor flies the instructions in force through 3-DOF point-mass dynamics. Once per control cycle
$\Delta t = 1\ \mathrm{s}$ it reads the aircraft's state and the instructions in force, turns each instruction into the
rate it wants, inverts the equations of motion for the actuator commands that give these rates, and integrates the
cycle. It reads no procedure data and learns nothing. The landing judge decides how a flight ends and whether it
landed. The thesis describes the executor in Methodology, "Tier-2: Instruction Executor" (`mtd:executor`,
`mtd:inverse`), and the gates of the judge in Experiment, "Metrics".

The executor is one C++ implementation (`simulation/executor/cpp/`, module `_executor_cpp`). It serves the labeller's
closed-loop reading, the prior's free generation, the post-training's runs, the optimizer's replay and the backend's
live flights. The Python modules hold the constants, the inputs and the docstrings.

The formal executor spec is `executor/v31_20261101` (`ts-executor-spec-v11`), read by the instruction artefact
`instruction_language/v24_20261101`.

---

## 1 The plant

The state of the plant is the position (latitude $\phi$, longitude $\lambda$, height $H$ above mean sea level), the
airspeed $V$, the heading $\psi$, the flight path angle $\gamma$ and the mass $m$, plus the three actuators: thrust
fraction $\delta = T/T_{\max}$, bank $\mu$ and load factor $n$. Wind is not modelled, so airspeed equals ground speed
along the path, and track equals heading ($\chi = \pi/2 - \psi$, the track clockwise from north).

The dynamics are the 3-DOF point-mass equations of the thesis (Chapter 3), with the drag polar
$C_D = C_{D0} + k C_L^2$ and its stall extension. The airframe is OpenAP's for the aircraft type (`airframe = "openap"`):
its polar, $C_{L,\max}$, $T_{\max}$ and the thrust share that limits $\delta$.

**The airport frame.** The plant integrates in the airport frame $(e, n, u)$, the equirectangular projection centred
at the airport reference point. The position rates are the local velocity divided by the scale factors $s_e$, $s_n$.
The plant integrates the velocity components $(v_e, v_n, v_u)$ and adds the transport rate of the moving local frame
($-\boldsymbol{\omega} \times \mathbf{v}$); this is the same as the thesis's transport terms on $\dot\gamma$ and
$\dot\psi$.

**Integration.** Each cycle is two RK4 steps of 0.5 s (`constants.hpp`). The actuator lags are integrated in the same
RK4 steps.

**Actuators.** Each actuator follows its command with a first-order lag, $\dot a = (a_{\mathrm{cmd}} - a)/\tau_a$, with
$\tau_T = 1.5\ \mathrm{s}$, $\tau_\mu = 2.0\ \mathrm{s}$, $\tau_n = 0.8\ \mathrm{s}$ (assumed, not identified). The
command is held over the cycle.

## 2 One cycle

1. **Instruction to target.** Each primitive in force gives a target to reach at its arrival time
   $t_a = i\Delta + T_{\mathrm{lead}}$: the heading gives the target track $\chi^*$ (the runway course plus the heading
   value); the altitude and the angle give the target path angle $\gamma^*$ toward the level $u^*$; the speed gives the
   target ground speed, flown as the airspeed $V^* = V_g^*/\cos\gamma$, never below the stall speed. "Unspecified" speed
   flies the middle of the landing judge's speed window.
2. **Target to required rate.** For $z \in \{\chi, \gamma, V\}$, the rate spreads the remaining change over the
   remaining time, but over at least one cycle: $\dot z_{\mathrm{req}} = (z^* - z)/\max(T_{\mathrm{left}}, \Delta t)$,
   $T_{\mathrm{left}} = t_a - t$. The path angle ramps toward the commanded angle and is cut by the *stop angle* that
   levels off at $u^*$ without overshoot; once the level is captured (or the stop angle binds), the rate closes the gap
   in one cycle. A go-around climbs at the steady climb angle of the thrust ceiling at load factor 1, kept between 1.885° (the
   published minimum gradient) and 3°.
3. **Rate to actuator values.** In this order, because each uses the one before:
   - bank $\mu_{\mathrm{req}} = \arctan(V \dot\psi_{\mathrm{req}}/g)$, with $\dot\psi_{\mathrm{req}} = -\dot\chi_{\mathrm{req}}$;
   - load factor $n_{\mathrm{req}} = (\dot\gamma_{\mathrm{req}} V/g + \cos\gamma)/\cos\bar\mu$, with the mean bank
     $\bar\mu = \tfrac12(\mu + \mu_{\mathrm{end}})$ over the cycle;
   - thrust fraction $\delta_{\mathrm{req}} = \big(m(\dot V_{\mathrm{req}} + g\sin\gamma) + D(V, n_{\mathrm{req}})\big)/T_{\max}$.
4. **Actuator values to commands.** The thrust and load commands are solved from the closed-form lag so that the
   actuator reaches its wanted value at the end of the cycle:
   $a_{\mathrm{cmd}} = (a_{\mathrm{req}} - a e^{-\Delta t/\tau_a})/(1 - e^{-\Delta t/\tau_a})$. The bank is rolled at a
   bounded rate instead: the roll rate is $(\mu_{\mathrm{req}} - \mu)/\Delta t$ cut to $\pm p$, and the command is
   $\mu + \tau_\mu \cdot \text{rate}$. So the bank moves at most about 12° in one cycle.

The inverse neglects the transport terms; the next cycle starts from the state actually reached and corrects the
small error.

## 3 Limits

Each limit applies to the quantity it bounds, in this order:

| Quantity | Limit |
|---|---|
| Load factor | $0.5 \le n \le n_{\mathrm{up}}$, $n_{\mathrm{up}} = \min(2.0, n_{\mathrm{stall}})$ at the airspeed of the cycle's end |
| Bank | $|\mu| \le \min(\arccos(\cos\gamma/n_{\mathrm{up}}), 45°)$; also no more bank than the aircraft can still roll out of before its target track (*stop bank*) |
| Roll rate | $|\dot\mu| \le p = 15°/\mathrm{s}$ |
| Thrust fraction | $-0.2 \le \delta \le$ the OpenAP thrust share at the aircraft's height and speed; the negative part stands for flaps, gear and speedbrakes |

The bank limits cut $\mu_{\mathrm{req}}$ before $n_{\mathrm{req}}$ is computed.

## 4 Start of a flight

The executor starts at the first predicted step $i_0$ from the observed state there. The speed, track and path angle of
the start are read from the observed rows before it (`start_rule = "displacement-2s"`: the displacement over the last
2 s). The actuators start at bank 0, load factor 1 and the thrust solved at the first cycle.

## 5 Ends of a flight

A flight ends at the first of (`simulation/executor/ends.py`, C++ `flight.cpp`):

- **an approach crossing** of the threshold plane of the runway in force, with no go-around in force, lined up within
  30° and within the landing screen (1 000 m from the centreline, or half the spacing to a parallel runway): the landing
  judge then grades it;
- **a crossing of another runway** within 106.7 m of its centreline;
- **ground contact** before the threshold;
- **a dynamics failure**: a non-finite state, a speed out of range, or a stall (the lift needs more than
  $n_{\mathrm{stall}}$);
- **the time limit**: 1.5 times the flight's own observed time from its first predicted step, plus 900 s after each
  go-around. A flight taken over in a traffic window (training §3) has the same limit less the time of its given
  rows, counted from the takeover: a late takeover keeps the time its record allows (`Start.time_limit_s`).

## 6 Landing judge

A flight is *landed* ($\mathbb{I}_{\mathrm{land}} = 1$) when its approach crossing passes all gates
(`simulation/judge/`):

| Gate | Rule |
|---|---|
| Lined up | track within 30° of the runway course |
| Lateral | $|y_c| \le W_r/2$, the runway's half width |
| Vertical | $|h_c - (h_{\mathrm{LTP},r} + \mathrm{TCH}_r)| \le 22\ \mathrm{m}$; graded only where the runway has an LPV or Baro-VNAV approach, else indeterminate |
| Speed | $V_c$ inside $[V_{\min}, V_{\max}]$, the type's published approach speeds scaled by $\sqrt{m/m_{\mathrm{MALW}}}$ (the lower bound also by $\sqrt{\max(n,1)}$), plus 20 kt on the upper bound |

A crossing that fails a gate ends the flight as `landing_failed`. A go-around is the model's choice, not a judge's
decision. The landing rate is the share of landed flights in an evaluation set.

## 7 Public interface

- `ExecutorParams` and the spec on disk (`simulation/executor/params.py`, `spec.py`; `load_spec`).
- One flight: `simulation/executor/single.py` (`SingleExecutor`, `fly`). Many flights in a batch: `executor.Executor`.
- The record of a flight (`record.py`): its rows, its actuators, its end and its crossing.
- The ends and the landing judge (`ends.py`, `simulation/judge/`).
- The speed under "unspecified" as the executor flies it, for the speed mask (training §5): `speed.UnspecifiedSpeed`
  (a type at a mass, or at its maximum landing weight for an aircraft the executor does not fly; the true airspeed at a
  height), and of a flight the loop flies, at its own mass, `autopilot/start.py` `Loop.unspecified_speed`. Nothing else
  of the speed law or of the state's layout is read outside the executor.

## 8 Key code

| What | Where |
|---|---|
| The executor's parameters | `simulation/executor/params.py:57` (`ExecutorParams`) |
| The plant (frame, transport, RK4, lags) | `simulation/executor/cpp/src/plant.cpp` |
| The three laws (track, path angle, speed) | `simulation/executor/cpp/src/laws.cpp` |
| The inversion and the limits | `simulation/executor/cpp/src/inverse.cpp` |
| The cycle loop and the ends | `simulation/executor/cpp/src/flight.cpp`, `simulation/executor/ends.py` |
| The constants (substep, limits, time limit) | `simulation/executor/cpp/include/autopilot/constants.hpp` |
| The actuator time constants and roll rate | `simulation/aerodynamic_model/actuators.py` |
| The landing judge | `simulation/judge/landing.py`, `arrival.py`, `thresholds.py`, `speed_gate.py` |
