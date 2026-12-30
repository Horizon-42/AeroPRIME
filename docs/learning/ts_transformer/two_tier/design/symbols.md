# Symbols: the thesis's names in the code

**Summary.** The thesis gives the names of the design. The code was written
before many of these names were fixed, so it often uses others. This document maps each thesis symbol of the two-tier
model to the code's name (§2), and lists where the thesis text says something other than the code does (§3).

**How to read.** The thesis's names are the authority; the code is the fact.

- Where a code name differs from the thesis's, a comment at the code's definition gives the thesis's name
  (`Thesis: …`). The names themselves are not changed yet; whether to rename them is an open decision of the user.
- Where the thesis text differs from what the code does, §3 says what the code does. The design documents describe the
  code. A difference is either a thesis text to correct or a detail the thesis leaves out on purpose; §3 does not
  decide which.
- Symbols whose code name is the same or obvious ($\phi$, $\lambda$, $H$, $V$, $\gamma$, $m$, $g$, $R_N$, $R_M$, $K$,
  $\mathcal Q$, $q$, $\Delta$, $i$) are not listed.

Paths: `S/` = `simulation/`, `L/` = `learning/ts_transformer/`, `D/` = `data_pipe/`.

---

## 1 Names in the code that the thesis does not use

| Code word | Meaning | Thesis word |
|---|---|---|
| column | one of the five primitives | primitive $q$ |
| word | a value of a primitive; also a whole instruction step | instruction $u_i^q$, $u_i$ |
| sentence | an instruction sequence | $U$ |
| row | an instruction step on the $\Delta$ grid; also a 2 s data row | step $i$; sample $k$ |
| speaker | the prior with its masks and draws (constrained decoding) | $P_\Theta$ with $\mathbf M_i^q$ |
| draw | one run of a group | run $j$ |
| answering, answers | responsible for a loss of separation | responsible |
| stage A, B, C, D | labelling, pre-training, post-training with one commanded aircraft, with several | data, pre-training, phase 1, phase 2 |
| base | the pre-trained model | $\pi_{\mathrm{base}}$ |

## 2 Symbol map

### Problem and closed loop

| Thesis | Meaning | Code | Where |
|---|---|---|---|
| $k_0$, $S_{\mathrm{obs}}$ | last observed sample, the history | `OBSERVATION_S` (16 s), the observed rows | `S/traffic_scene/grid.py` |
| $i_0$ | first predicted step | `first_step`, `first_step_s` | `L/prior/model.py`, `L/post/scene.py` |
| $\mathcal N_k$, $\nu$ | surrounding aircraft | recorded aircraft, `recorded` | `L/post/scene.py`, `L/multi/windows.py` |
| $D_{\mathrm h}$, $D_{\mathrm v}$ | separation minima | `FAA_RADAR_NM`, `FAA_VERTICAL_FT` | `S/traffic_scene/runway_schedule.py` |
| $\mathrm{Exec}$ | the executor | `Executor`, `SingleExecutor` | `S/executor/` |
| $\mathbb I_{\mathrm{land}}$ | landing indicator | outcome `landed` | `S/judge/landing.py` |

### Vocabulary

| Thesis | Meaning | Code | Where |
|---|---|---|---|
| rwy, hdg, alt, fpa, spd | the primitives | `"runway"`, `"heading"`, `"altitude"`, `"angle"`, `"speed"` (`COLUMNS`) | `S/vocabulary/words.py` |
| $\bar u_i$ | instructions in force | `InForce`, `words_in_force` | `S/vocabulary/`, `L/prior/batch.py` |
| $T_{\mathrm{lead}}$ | lead | `heading_lead_s`, `angle_lead_s`, `speed_lead_s`; `L` in docstrings | `S/vocabulary/spec.py` |
| $\Delta$ | instruction interval | `interval_s`, `row_interval_s` | `S/vocabulary/interval.py` |
| $\epsilon$ | altitude tolerance | `altitude_tolerances`, `altitude_tolerance_m` | `S/vocabulary/words.py` |
| $N_{\mathrm{cand}}$ | candidates of the runway primitive | `len(candidates)` | `S/vocabulary/airport.py` |

### Prior: inputs

| Thesis | Meaning | Code | Where |
|---|---|---|---|
| $\boldsymbol\kappa_i$ | kinematic state | `own`, `OWN_FEATURES` | `L/prior/batch.py` |
| $h_i - E$, $v_i$, $w_i$, $m_i$ | its four features | `height_above_elevation`, `ground_speed`, `vertical_rate`, `no_motion` | `L/prior/batch.py` |
| $\delta$ | look-back of the finite difference | the 2 s row step | `L/prior/inputs.py` |
| $\mathbf a_i$ | time since each primitive was issued | `since` | `L/prior/inputs.py` |
| $g_i$ | go-around flag | `go_around` | `L/prior/inputs.py` |
| $\bar\psi_i$ | heading in force | `heading_in_force` | `L/prior/inputs.py` |
| $\mathbf c_i^k$ | runway vector | `candidates`, `CANDIDATE_FEATURES` | `L/prior/batch.py` |
| $d_{i,k}$, $y_{i,k}$, $\Delta h_{i,k}$ | distance, cross-track, height above threshold | `before_threshold`, `right_of_final`, `height_above_threshold` | `L/prior/batch.py` |
| $\sin/\cos(\chi_i-\psi_k)$ | track angle error | `motion_minus_course_sin`, `_cos` | `L/prior/batch.py` |
| $\Delta h_{i,k} - g_k(d_{i,k})$ | height above the glidepath | `height_above_glidepath` | `L/prior/batch.py` |
| $\mathbf o_{i,j}$ | traffic features | `TOKEN_FEATURES` (edge + motion features) | `L/post/edges.py` |
| $\zeta_i^j - \zeta_i$ | in-trail distance | `clock_ahead` (on the approach clock) | `L/post/edges.py` |
| $\tau^\star_{i,j}$ | time to the closest approach | `cpa_time` | `L/post/edges.py` |

### Prior: network

| Thesis | Meaning | Code | Where |
|---|---|---|---|
| $\Theta$ | parameters of the prior | `Prior` | `L/prior/model.py` |
| $\mathbf W_{\mathrm{cont}}$ | projection of the continuous inputs | `Prior.state` | `L/prior/model.py` |
| $\mathbf E_q$ | lookup tables of the values in force | `Prior.in_force` | `L/prior/model.py` |
| $\mathbf z_i^k$, MLP | runway token | `Prior.candidate`, `tokens` | `L/prior/model.py` |
| $\mathrm{AttnPool}$ | pooling over the runway tokens | `CandidatePool` | `L/prior/model.py` |
| $\mathbf W_r$, $\mathbf r_0$ | runway projection, default vector | `Prior.runway_in_force`, `Prior.no_runway` | `L/prior/model.py` |
| C-Attn | causal self-attention | the time attention of `Layer` | `L/prior/model.py` |
| T-Attn | Traffic Attention | `TrafficAttention` | `L/post/traffic_attention.py` |
| J-Attn | Joint Control Attention | `JointAttention` | `L/multi/joint.py` |
| $\mathcal N_i$ | neighbours at step $i$ | the traffic tokens | `L/post/edges.py` |
| $\mathcal W_i$ | other commanded aircraft | the joint rows | `L/multi/joint.py` |
| $\mathrm{Head}_q$ | head of primitive $q$ | `Prior.heads[name]` | `L/prior/model.py` |
| $\boldsymbol\eta^{\mathrm{fix}}$, $\boldsymbol\eta^{\mathrm{cand}}$ | runway logits | `runway_fixed`, `runway_query` | `L/prior/model.py` |
| $\mathbf M_i^q$ | feasibility mask | `Permitted`, `column_mask` | `L/prior/speaker.py`, `S/vocabulary/grammar.py` |
| $B$ | aircraft in one cache | the batch dimension of `Past` | `L/prior/cache.py` |
| $d_{\mathrm{model}}$, $L$, $h$, $d_{\mathrm{ff}}$ | size | `d_model`, `layers`, `heads`, `feedforward` | `L/prior/model.py` (`PriorConfig`) |

### Executor

| Thesis | Meaning | Code | Where |
|---|---|---|---|
| $\mu$ | bank | `bank`; $\varphi$ in docstrings | `S/executor/cpp/src/inverse.cpp`, `S/dynamics/inverse.py` |
| $\bar\mu$ | mean bank over the cycle | `bank_mean_rad`; $\bar\varphi$ in docstrings | `S/executor/cpp/src/inverse.cpp` |
| $\delta$ | thrust fraction | `thrust_fraction`; `x` in docstrings | `S/dynamics/inverse.py` |
| $\tau_T$, $\tau_\mu$, $\tau_n$ | actuator time constants | `thrust_time_constant_s`, `bank_time_constant_s`, `load_time_constant_s`; $\tau_x$, $\tau_\varphi$ in comments | `S/executor/params.py`, `S/aerodynamic_model/actuators.py` |
| $p$ | roll-rate limit (rad/s) | `bank_rate_deg_s`, `ROLL_RATE_DEG_S` (deg/s) | `S/executor/params.py`, `S/aerodynamic_model/actuators.py` |
| $a_{\mathrm{cmd}}$, $a_{\mathrm{req}}$ | actuator command, wanted value | `u`, `a*` in docstrings | `S/dynamics/inverse.py` |
| $\dot z_{\mathrm{req}}$, $\mu_{\mathrm{req}}$, … | required values | `…*` (a star), `target` | `S/executor/cpp/src/laws.cpp` |
| $T_{\mathrm{left}}$ | remaining time to the target | `to_go`, `to_go_s` | `S/executor/cpp/src/laws.cpp` |
| $u^*$ | target height | the level `T` in docstrings (clashes with thrust) | `S/executor/cpp/src/laws.cpp` |
| $n_{\mathrm{up}}$ | upper load-factor limit | `load_ceiling` | `S/executor/cpp/src/inverse.cpp` |
| $s_e$, $s_n$ | frame scale factors | unnamed terms of the position rates | `S/executor/cpp/src/plant.cpp` |

### Landing judge (Experiment, Metrics)

| Thesis | Meaning | Code | Where |
|---|---|---|---|
| $y_{\mathrm c}$ | lateral offset at the crossing | `cross_track_m` | `S/judge/arrival.py` |
| $h_{\mathrm c}$ | height at the crossing | the vertical deviation `vertical_m` | `S/judge/arrival.py`, `thresholds.py` |
| $V_{\mathrm c}$ | speed at the crossing | `crossing_speed_ms` | `S/judge/arrival.py` |
| $[V_{\min}, V_{\max}]$ | speed window | `SpeedGateBounds.lower_ms`, `.upper_ms` | `S/judge/speed_gate.py` |

### Training

| Thesis | Meaning | Code | Where |
|---|---|---|---|
| $T_{\mathrm w}$ | span of a window | `span_s`, `SPANS_S`; `L` in docstrings | `L/multi/windows.py`, `L/campaign/multi_round.py` |
| $t_0$ | first commanded step of the anchor | `first_step_s` of the anchor | `L/multi/windows.py` |
| $c$ (window) | compression factor | `c`, `c_min`, `COMPRESSED_C_MIN` | `L/campaign/round_settings.py` |
| $r_{\mathrm{land}}$ | landing term | `reward` | `L/post/reward.py` |
| $\xi$ | number of go-arounds | `go_arounds` | `L/post/reward.py` |
| $\mathcal P_a$ | conflict partners | `conflict_partners` | `L/multi/credit.py` |
| $\tilde r_a$ | credited reward | `conflict_rewards` | `L/multi/credit.py` |
| responsible | responsible for a loss | `Answering`, "answers" | `L/multi/separation.py` |
| $M$ | runs of a group | `continuations`, `CONTINUATIONS` | `L/post/branches.py` |
| $r_{\mathrm{smooth}}$; $n_{\mathrm{hdg}}$, $n_{\mathrm{fpa}}$ | smooth term; reversal counts | `reversal_advantages`; `heading_reversals`, `angle_reversals` | `L/post/branches.py`, `L/post/turns.py` |
| $r_{\mathrm{cap}}$ | capacity term | minus `waste_s` (`wastes`, reference `LEADER`) | `L/multi/spacing.py` |
| $k$, $c$ (capacity) | margin, cap | `waste_margin`, `waste_cap` | `L/campaign/multi_settings.py` |
| $r_{\mathrm{surv}}$, $t_{\mathrm{loss}}$ | survival term, time to the loss | `late_advantages`, `lost_s` | `L/post/branches.py` |
| $\lambda_{\mathrm{smooth}}$, $\lambda_{\mathrm{cap}}$, $\lambda_{\mathrm{surv}}$ | tied-term weights | `reversal_weight`, `waste_weight`, `late_weight`; $\beta$, $\beta_w$ in a docstring | `L/campaign/multi_settings.py`, `L/post/branches.py` |
| — (not in the thesis) | margin shortfall $s$, its band $k_{\mathrm m}$ and weight $\lambda_{\mathrm m}$ (design names, `training.md` §5) | `Sentence.shortfall`, `shortfall_margin`, `shortfall_weight`; λ_m and k in docstrings | `L/campaign/window_loop.py`, `L/post/branches.py`, `L/campaign/multi_settings.py` |
| — (not in the thesis) | failed windows flown again, their number $N$ | `replay_windows`, `with_replayed` | `L/campaign/multi_replay.py` |
| $\sigma_a$ | spread of the credited rewards | `Group.spread` | `L/post/branches.py` |
| $\mathcal G_{\mathrm{out}}$ | groups whose rewards differ | `Group.informative` | `L/post/branches.py` |
| $\mathcal C$ | counted steps | `counted` | `L/post/loss.py` |
| $\Theta_{\mathrm{old}}$ | sampling model | `PassStart` | `L/post/loss.py` |
| $\varepsilon$ | clip range | `CLIP` | `L/post/loss.py` |
| $\mathcal L_{\mathrm{KL}}$, $\delta_{j,i}^q$ | KL loss, log-ratio | `_pull_words`, the gap `b − p` | `L/post/loss.py` |
| $\beta$ | KL weight | `KL_WEIGHT`, `kl_weight` | `L/post/loss.py`, `L/campaign/multi_settings.py` |
| $\eta^*$, $\eta$ | range-test rate, peak rate | `range_choice`, `lr` | `L/prior/train.py` |

## 3 Where the thesis text differs from the code

Each item: what the code does, and where. Items marked *(left out)* are details that the thesis does not give; the
others contradict a thesis statement.

### Vocabulary and labelling

1. The heading primitive has 72 classes plus "unchanged" (`Words.n_heading`), not 71 + 1.
2. The speed primitive is a ground speed, not an airspeed; the executor flies it as $V^* = V_g^*/\cos\gamma$.
3. The labeller reads on the 2 s data rows and then puts the values on the $\Delta$ grid (`interval`); it does not
   read once every $\Delta$.
4. There is no "merge adjacent segments under thresholds" step: the heading uses hysteresis (a new value when the
   track leaves the value by more than half a step), the altitude, angle and speed use piecewise-straight fits.
5. There are three leads, one per kind of target (heading, angle, speed); the altitude and go-around values move with
   the angle lead. All three are 4 s, so $T_{\mathrm{lead}} = 4$ s holds.
6. The closed-loop reading flies from $i_0$ to the end of the flight (past the end of the observed track), not over a
   fixed horizon. Its corrections are heading and descent angle only; the speed is never corrected; the tolerance
   narrows while "no level-off" is in force, and on the lined-up final the references are the centreline and the
   published glidepath.
7. *(left out)* The angle primitive also holds "level" and "climb".
8. *(left out)* The 16 s of observation are counted from the flight's first step on the $\Delta$ grid.

### Prior

9. *(left out)* $\mathbf a_i$ enters as $\log(1 + t/2\,\mathrm s)/5$; a go-around does not reset the runway's time.
10. *(left out)* A layer norm follows the last layer, before the heads.
11. T-Attn layer-norms only the query, not the traffic tokens. The output projections of T-Attn and J-Attn start at 0.
12. $\mathbf r_0$ is used only before the first runway value (a go-around keeps the runway in force).
13. The procedure masks and the grammar apply whenever the speaker speaks: free generation of the base model as well
    as post-training.
14. The traffic masks are the caller's, in post-training, one of them per campaign (the setting `speed_mask`): the
    speed mask, on the speed column, when both aircraft are established (under the default rule `crossing` only while
    the commanded one is more than 5 NM out; the rule `least-gap`, D307, has no such bound), or the separation mask
    (the rule `separation`, D310): every column of a row, from a 96 s prediction judged by the separation rules
    (`training.md` §5).
15. *(left out)* A third go-around is masked (`MOST_GO_AROUNDS = 2`), so $\xi \le 2$.
16. *(left out)* $\tau^\star_{i,j} = 120$ s when the relative speed is 0.
17. The base model's epoch is chosen on the selection days, not the validation days.
18. `TrainConfig`'s defaults (150 epochs, patience 15, constant rate) are not the thesis's; the formal base used
    `prior_holdout` (120 epochs, cosine, $\eta = \eta^*/10$), which matches the thesis.

### Executor

19. The bank is not dead-beat: the roll rate is $(\mu_{\mathrm{req}} - \mu)/\Delta t$ cut to $\pm p$, and the command is
    $\mu + \tau_\mu \cdot$ rate. Only the thrust and load commands use the closed-form lag.
20. *(left out)* The bank is also capped by the bank that the aircraft can still roll out of before its target track.
21. $\bar\mu$ is the mean of the present bank and the bank at the cycle's end under the lag, not of $\mu$ and
    $\mu_{\mathrm{req}}$.
22. Each cycle is two RK4 steps of 0.5 s, and the lags are integrated by RK4, not by the closed form.
23. *(left out)* The plant integrates $(v_e, v_n, v_u)$ with the transport term $-\boldsymbol\omega\times\mathbf v$,
    which is equivalent to the thesis's transport terms on $\dot\gamma$, $\dot\psi$.
24. *(left out)* After a level is captured (or the stop angle binds), the path-angle rate closes the gap in one cycle;
    a go-around climbs at the thrust ceiling's steady angle, clamped to 1.885°–3°.
25. *(left out)* "Unspecified" speed flies the middle of the judge's speed window; the target speed is floored at stall.
26. *(left out)* The thrust ceiling is OpenAP's thrust share at the height and speed, not $\delta \le 1$.
27. *(left out)* Only an approach crossing of the runway in force, with no go-around in force, inside the landing screen,
    can land. Other ends: crossing another runway, a failed crossing, ground contact, a dynamics failure (a stall ends
    the flight), the time limit (1.5 × the flight's time, + 900 s per go-around).
28. The vertical gate is graded only where the runway has an LPV or Baro-VNAV approach; elsewhere it is indeterminate.

### Training

29. The KL weight's code default is 0.04 (`KL_WEIGHT`); phase 2 (D298) uses 0.01 as the thesis says. Phase 1 has no
    KL setting and always uses 0.04.
30. *(left out)* Stage C's loss has a data term (the pre-training loss on training sequences), weight 1.0 by default;
    stage D has none (weight 0 in both formal phases, then deleted, the user 2026-11-17).
31. $\Theta_{\mathrm{old}}$ is the model at the start of the round's training pass, not of each update.
32. The thesis text gives $M = 4$; its table gives 8 (phase 1) and 4 (phase 2), as the formal runs do. The code
    default is 8.
33. The smooth term applies when the credited rewards are tied and above 0, not "when all runs land"; the capacity term
    additionally needs every run landed.
34. *(left out)* The capacity term's landing times are on a clock that removes the threshold stagger of a parallel
    runway. The code default reference is the record (`RECORD`); the thesis's reference is the leader (`LEADER`), as D298.
35. The tied-term weights' code defaults are 0; no code solves the weighting rule. A round records the sums the rule
    needs, and the weights are settings (D298: 0.019, 0.0077, 0.082).
36. The compression factor is drawn in $[0.8, 1)$ for compressed windows and $[0.6, 0.8)$ for the *compressed further*
    windows of phase 2; the union is the thesis's $[0.6, 1)$. Phase 1's formal run had no compressed windows.
37. The dual clip (3.0 in phase 2) bounds the loss of a negative advantage; it is in the thesis's table, not in its
    equation.
38. Rounds are chosen on the selection days, not the validation days. No rule that stops after six rounds without gain
    was found in the code.
39. *(left out)* The anchor of a window B is always responsible for a loss with a recorded aircraft.
40. *(left out)* A window whose commanded aircraft failed in all $M$ runs gets 4 more runs in phase 2
    (`failed_extra_draws`).
41. *(left out)* A tied term of the margin shortfall (D301; `training.md` §5), 0 by default and not used in phase 2:
    in a tied group whose aircraft landed in every run or lost separation in every run, $-\lambda_{\mathrm m}(s_j -
    \bar s)$, with $s$ the time inside $1 + k_{\mathrm m}$ times the minimum against the aircraft it must give way to.
42. *(left out)* Failed windows flown again in the next round (D302; `training.md` §5), 0 by default and not used in
    phase 2.

### Notes on the code

- `L/campaign/prior_choice.py`: the comment on `CHOICE` ("A scored worst") is older than the size choice; the chosen
  size is A (`prior.md`).
- `L/post/branches.py`'s docstring calls the tied-term weights $\beta$ and $\beta_w$, which clashes with the thesis's
  KL weight $\beta$; the thesis's names are $\lambda_{\mathrm{smooth}}$, $\lambda_{\mathrm{cap}}$.
