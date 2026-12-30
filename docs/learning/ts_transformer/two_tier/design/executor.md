# The executor (Tier 2) and the landing judge

**Summary.** The executor flies the words in force through 3-DOF point-mass dynamics in the wind. Once per control
cycle $\Delta t = 1\ \mathrm{s}$ it reads the aircraft's state and the words in force, turns each word into the rate it
wants, inverts the equations of motion for the actuator commands that give these rates, and integrates the cycle. It
reads no procedure data and learns nothing. The landing judge decides how a flight ends and whether it landed. The
thesis describes the executor in Methodology, "Tier-2: Instruction Executor" (`mtd:executor`, `mtd:inverse`), and the
gates of the judge in Experiment, "Metrics".

The executor is one C++ implementation (`simulation/executor/cpp/`, module `_executor_cpp`). It serves the labeller's
closed-loop reading, the prior's free generation, the post-training's runs, the optimizer's replay and the backend's
live flights. The Python modules hold the constants, the inputs and the docstrings. The executor spec on disk is
`ts-executor-spec-v14` (`ExecutorParams`, `load_spec`).

---

## 1 The plant

The state of the plant is the position (latitude $\phi$, longitude $\lambda$, height $H$ above mean sea level), the
airspeed $V$, the heading $\psi$, the air path angle $\gamma$ and the mass $m$, plus the three actuators: thrust
fraction $\delta = T/T_{\max}$, bank $\mu$ and load factor $n$.

The dynamics are the 3-DOF point-mass equations of the thesis (Chapter 3), with the drag polar
$C_D = C_{D0} + k C_L^2$ and its stall extension. The airframe is OpenAP's for the aircraft type (`airframe = "openap"`):
its polar, $C_{L,\max}$, $T_{\max}$ and the thrust share that limits $\delta$.

**The wind.** Under a spec whose `words_frame` is `air`, every flight flies in its airport's wind field
(`data/wind_field/<ICAO>`, from MADIS reports; `executor.in_wind`, C++ `WindGrid`) at the UTC time of each cycle: the
ground velocity is the air velocity plus the wind. A point the field does not know is refused. Under `ground` there is
no wind, and airspeed and ground speed are one.

**The airport frame.** The plant integrates in the airport frame $(e, n, u)$, the equirectangular projection centred
at the airport reference point. The position rates are the local velocity divided by the scale factors $s_e$, $s_n$.
The plant adds the transport rate of the moving local frame ($-\boldsymbol{\omega} \times \mathbf{v}$); this is the
same as the thesis's transport terms on $\dot\gamma$ and $\dot\psi$.

**Integration.** Each cycle is two RK4 steps of 0.5 s. The actuator lags are integrated in the same RK4 steps.

**Actuators.** Each actuator follows its command with a first-order lag, $\dot a = (a_{\mathrm{cmd}} - a)/\tau_a$, with
$\tau_T = 1.5\ \mathrm{s}$ ($\tau_{T\uparrow} = 2.7\ \mathrm{s}$ while the thrust rises), $\tau_\mu = 2.0\ \mathrm{s}$,
$\tau_n = 0.8\ \mathrm{s}$ (assumed, not identified). The command is held over the cycle.

## 2 The laws: words to rates

Each word says the value reached one step $\Delta$ after it is heard (`vocabulary.md` §2). A word is heard on the cycle
that starts its row; a word said again at another step is a new word, and its clock starts again.

- **Heading** (`Lateral`). The heading word is relative to the course of the runway in force when it is heard:
  $\theta = \mathrm{course}(R) + \text{value}$. The executor keeps that target until the next heading word, so a change
  of $R$ alone does not turn the aircraft. The rate spreads the error over the time left in the step, at least one
  cycle: $\dot\chi^* = e/\max(t_{\mathrm{heard}} + \Delta - t,\ \Delta t)$. A new word moves the target the short way from
  the old word, so a turn said word by word keeps its way while the aircraft lags it. Nothing here limits the rate; the
  inverse (§3) does.
- **Speed** (`Speed`). An indicated speed word is flown as the true airspeed $V^* \sqrt{\rho_0/\rho(h)}$ (a ground speed
  word as $V_g^*/\cos\gamma$, no wind). The rate is $(V^* - V)/\max(t_{\mathrm{heard}} + \Delta - t,\ \Delta t)$. No speed
  is asked for under the speed floor, the stall speed at this cycle's load factor times $k_s$. A go-around flies the
  speed word in force too.
- **Altitude: the angle law** (an angle class; `Vertical`). From the ground path angle flown when the word is heard,
  the path angle asked goes linearly to the angle said over the step, then holds it until a new altitude word — the
  one model of `vocabulary.md` §3 (C++ `reach.hpp`, `ramp_height_m`). The angle is asked at the end of each cycle, again
  each cycle from the path angle actually flown and the time left (at least one cycle), so the load factor's lag is made
  up by the end of the step.
- **Altitude: the capture** (a level class). A level has no due time. Until the capture starts, the law flies the path
  angle that reaches $T$ one step after the word is heard, solved again each cycle with the same model and aimed at
  least `VERTICAL_AIM_S` (3 s) ahead, within the flyable angles. The capture starts on the cycle where the vertical
  speed this asks toward $T$ reaches $v = \sqrt{a_c\,|T - h|}$; then $\tau = v/a_c$ is fixed (at least 3 s), and the
  law asks the vertical speed $(T - h)/\tau$: the vertical acceleration starts at $a_c$ and falls exponentially, so the
  aircraft settles on $T$ without overshoot and flies level there. $a_c = 0.05\,g$, the vertical acceleration of an
  altitude capture in SESAR's TCAP requirement REQ-TCAP.0019; $\tau = \dot h_0 / a_c$ is the time constant of the
  Sperry patent US 4,609,988 (`docs/literature/altitude_capture/README.md`). $a_c$ is the vocabulary spec's
  (`level_capture_accel_mps2`) and the executor spec copies it (`capture_accel_mps2`). A level said while the aircraft
  already moves toward it faster than the capture speed levels off as fast as the normal acceleration allows: it passes
  $T$ by at most the stop point at the word plus the executor's lag.
- **The ground and the air.** The angle words and the model are over the ground. In the wind the law flies the air path
  angle that gives the ground path angle at this ground speed and airspeed: $\sin\gamma_a = G\tan\gamma_g/V$.
- **The lag is the executor's own.** The model the masks read has no lag. The inner loop flies the path angle to the
  angle the law asks through the load factor's lag $\tau_n$: the load factor already in the lag is counted (where the
  path angle goes if the load factor returns to the one that holds it), and the rest closes as
  $\exp(-t/\texttt{VERTICAL\_SETTLE\_S})$ (1 s), with no overshoot. So the flown height may leave the model's by up to
  about one step's lag (measured within 9 m, `LAG_PAST_BOUNDS_M`); the next row reads the state actually flown, so it
  does not add up.
- **The go-around.** "Go-around" changes no target. While $G$ is true and the aircraft is below the missed approach
  altitude $M$ of the runway in force, the go-around's bank limit $\mu_{\mathrm{GA}}$ holds (`flight.cpp`
  `go_around_climb`). The climb itself comes from the altitude words, which mask rule 13 keeps between the aircraft and
  $M$.

## 3 Rates to commands

In this order, because each uses the one before (`inverse.cpp`):

- bank $\mu_{\mathrm{req}} = \arctan(V \dot\psi_{\mathrm{req}}/g)$, with $\dot\psi_{\mathrm{req}} = -\dot\chi_{\mathrm{req}}$;
- load factor $n_{\mathrm{req}} = (\dot\gamma_{\mathrm{req}} V/g + \cos\gamma)/\cos\bar\mu$, with the mean bank
  $\bar\mu = \tfrac12(\mu + \mu_{\mathrm{end}})$ over the cycle;
- thrust fraction $\delta_{\mathrm{req}} = \big(m(\dot V_{\mathrm{req}} + g\sin\gamma) + D(V, n_{\mathrm{req}})\big)/T_{\max}$.

The thrust and load commands are solved from the closed-form lag so that the actuator reaches its wanted value at the
end of the cycle: $a_{\mathrm{cmd}} = (a_{\mathrm{req}} - a e^{-\Delta t/\tau_a})/(1 - e^{-\Delta t/\tau_a})$. The bank is
rolled at a bounded rate: the roll rate is $(\mu_{\mathrm{req}} - \mu)/\Delta t$ cut to $\pm p$, and the command is
$\mu + \tau_\mu \cdot \text{rate}$. The inverse neglects the transport terms; the next cycle starts from the state
actually reached.

## 4 Limits

Each limit applies to the quantity it bounds, in this order:

| Quantity | Limit |
|---|---|
| Load factor | $0.5 \le n \le n_{\mathrm{up}}$, $n_{\mathrm{up}} = \min(2.0, n_{\mathrm{stall}})$ at the airspeed of the cycle's end; and $|n \cos\bar\mu - \cos\gamma| \le a_n/g$ |
| Bank | $|\mu| \le \min(\arccos(\cos\gamma/n_{\mathrm{up}}), \mu_{\max}, \arctan(V\omega_{\max}/g))$; in a go-around under $M$ also $\le \mu_{\mathrm{GA}}$; and no more bank than the aircraft can still roll out of before its target heading |
| Roll rate | $|\dot\mu| \le p$ |
| Airspeed asked for | at least $k_s V_s(n)$; its rate $|\dot V_{\mathrm{req}}| \le a_l$ |
| Thrust lag | $\tau_T$ while the thrust falls, $\tau_{T\uparrow}$ while it rises (plant and inverse alike) |
| Thrust fraction | $-0.2 \le \delta \le$ the OpenAP thrust share at the aircraft's height and speed; the negative part stands for flaps, gear and speedbrakes |

The bank limits cut $\mu_{\mathrm{req}}$ before $n_{\mathrm{req}}$ is computed. The values are the spec's
(`ExecutorParams`), those of an airliner in service (sources in `docs/simulation/executor/realism_review.zh.md`):

| Setting | Value | Source |
|---|---|---|
| $p$ (`bank_rate_deg_s`) | 5°/s | FAA Order 8260.3G App. E §4 ¶6.a; PANS-OPS (25° in 5 s) |
| $\mu_{\max}$ (`bank_max_deg`) | 30° | recorded turning rows p99 28.9°; with $\omega_{\max}$ the PANS-OPS approach rule |
| $\omega_{\max}$ (`turn_rate_max_deg_s`) | 3°/s | PANS-OPS Doc 8168 Vol II Table I-2-3-1 note 2 |
| $a_l$ (`longitudinal_accel_max_mps2`) | 0.61 m/s² | BADA 3.7 §5.2 (2 ft/s²) |
| $\tau_{T\uparrow}$ (`thrust_up_time_constant_s`) | 2.7 s | 14 CFR 25.119 (go-around thrust in 8 s) |
| $\mu_{\mathrm{GA}}$ (`go_around_bank_max_deg`) | 15° | PANS-OPS Doc 8168 Vol II I-4-6 6.4.3 f) |
| $a_n$ (`normal_accel_max_mps2`) | 1.524 m/s² | BADA 3.7 §5.2 (5 ft/s²) |
| $k_s$ (`speed_floor_stall_ratio`) | 1.23 | 14 CFR 25.125(b)(2)(i)(A) |
| $a_c$ (`capture_accel_mps2`) | 0.49 m/s² (0.05 g) | SESAR TCAP REQ-TCAP.0019 |

**The variation** (`executor.variation`). One seed, given by the caller, governs the whole executor; no seed means
every flight flies the spec's values. A flight's draw depends on the seed and its flight key only, so the same flight
flies the same values in any batch, order or way to fly. Each varied value has its own factor, uniform in
$[0.7, 1]$ (`variation_floor`): the rates $p$, $\omega_{\max}$ and $a_l$ are multiplied by it, the time constants
$\tau_T$, $\tau_\mu$, $\tau_n$ divided by it. The normal acceleration $a_n$ is not varied: the masks and the labels
read it at its full value. The window loops' masks predict each flight by its own drawn values
(`ExecutorParams.motion`).

## 5 Start of a flight

The executor starts at the first predicted step $i_0$ from the observed state there. The speed, heading and path angle
of the start are read from the observed rows before it (`start_rule = "displacement-2s"`: the displacement over the last
2 s). The actuators start at bank 0, load factor 1 and the thrust solved at the first cycle.

## 6 Ends of a flight

A flight ends at the first of (`simulation/executor/ends.py`, C++ `flight.cpp`; the judge reads the same tests on the
rows, and refuses a flight the two end at different rows):

- **an approach crossing** of the threshold plane of the runway in force, with no go-around in force, lined up within
  30° and within the landing screen (1 000 m from the centreline, or half the spacing to a parallel runway): the landing
  judge then grades it;
- **a crossing of another runway** within its course half-width at the threshold (106.7 m);
- **ground contact**: below the threshold elevation of the runway in force, or below the airport's terrain grid away
  from every candidate's threshold;
- **a dynamics failure**: a non-finite state, a speed out of range, or a stall;
- **the time limit**: 1.5 times the flight's own observed time from its first predicted step, plus 900 s after each
  go-around. A flight taken over in a traffic window (`training.md` §3) has the same limit less the time of its given
  rows, counted from the takeover.

## 7 Landing judge

A flight is *landed* ($\mathbb{I}_{\mathrm{land}} = 1$) when its approach crossing passes all gates
(`simulation/judge/`, `landing_judge.landing_verdict`):

| Gate | Rule |
|---|---|
| Lined up | track within 30° of the runway course |
| Lateral | $|y_c| \le W_r/2$, the runway's half width |
| Vertical | $|h_c - (h_{\mathrm{LTP},r} + \mathrm{TCH}_r)| \le 22\ \mathrm{m}$; graded only where the runway has an LPV or Baro-VNAV approach, else indeterminate |
| Speed | the airspeed $V_c$ inside $[V_{\min}, V_{\max}]$, the type's published approach speeds scaled by $\sqrt{m/m_{\mathrm{MALW}}}$ (the lower bound also by $\sqrt{\max(n,1)}$), plus 20 kt on the upper bound |

A crossing that fails a gate ends the flight as `landing_failed`. A go-around is the model's choice, not a judge's
decision. The landing rate is the share of landed flights in an evaluation set.

**The word checks** (`vocabulary.checks.tube_checks`) are a readout, not an outcome. Each word has a tube around the
flown track; on a flown track the tube of an angle word reads the angle law: the height one step on is the ramp from the
track's own path angle at the word's row to the angle said (`checks.Ramp`), then the line at the angle said. On an
observed track (the labeller's) the tube is the straight line from the word's row. A level word's tube lies between the
start height and $T$. The share of flights whose every word keeps its tube is the "flew the sentence" readout.

## 8 Public interface

- `ExecutorParams` and the spec on disk (`simulation/executor/params.py`, `spec.py`; `load_spec`). An executor spec
  opens only for executor code that flies its reference tracks within the bounds (`conformance/` beside the spec: 286
  labelled train flights, flown again in every way within 1e-6 m).
- One flight: `simulation/executor/single.py` (`SingleExecutor`, `fly`). Many flights: `executor.Executor` (a
  single-aircraft batch, or a multi-aircraft batch with each flight from its own cycle).
- The record of a flight (`record.py`) and what was flown (`executor.Flown`).
- The ends and the landing judge (`ends.py`, `simulation/judge/`, `simulation/landing_judge.py`).
- How the masks predict an aircraft this executor flies: `ExecutorParams.motion` (`vocabulary.masks.motion.Motion`).
- A type's approach-speed window, for the speed masks and the separation mask: `speed.ApproachWindow`; of a flight
  the loop flies, at its own mass, `autopilot/start.py` `Loop.approach_window`.

## 9 Key code

| What | Where |
|---|---|
| The executor's parameters | `simulation/executor/params.py:93` (`ExecutorParams`) |
| The variation | `simulation/executor/variation.py:36` (`SCALED`, `SLOWED`) |
| The wind | `simulation/executor/in_wind.py`, C++ `cpp/src/frame.cpp` (`WindGrid`) |
| The plant (frame, transport, RK4, lags) | `simulation/executor/cpp/src/plant.cpp` |
| The three laws | `simulation/executor/cpp/src/laws.cpp:49` (`Lateral::rate`), `:70` (`Vertical::rate`), `:148` (`Speed::rate`) |
| The law constants (settle, aim) | `simulation/executor/cpp/include/autopilot/laws.hpp:66`, `:69` |
| The reach model the vertical law reads | `simulation/vocabulary/cpp/include/reach/reach.hpp` |
| The inversion and the limits | `simulation/executor/cpp/src/inverse.cpp` |
| The cycle loop, the go-around climb and the ends | `simulation/executor/cpp/src/flight.cpp:75`, `:133`; `simulation/executor/ends.py` |
| The constants (substep, load factor limits, time limit) | `simulation/executor/cpp/include/autopilot/constants.hpp` |
| The actuator time constants and roll rate | `simulation/aerodynamic_model/actuators.py` |
| The landing judge | `simulation/landing_judge.py`, `simulation/judge/` (`arrival.py`, `thresholds.py`, `speed_gate.py`) |
| The word checks | `simulation/vocabulary/checks.py` (`Ramp`, `tube_bounds`, `tube_checks`) |
