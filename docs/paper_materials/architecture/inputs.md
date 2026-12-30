# Inputs of the prior

Source: `docs/learning/ts_transformer/two_tier/design/prior.md` §2, §9; code `learning/ts_transformer/prior/inputs.py`.
LaTeX version: `inputs.tex`.

Paper names (the code keeps its own):

| Paper | Code |
|---|---|
| aircraft kinematic state $\mathbf{s}_i$ | own state — `own`, `OWN_FEATURES` |
| runway vector $\mathbf{r}_{i,k}$ | candidate vector — `candidates`, `CANDIDATE_FEATURES` |

## Table 1 — Aircraft kinematic state $\mathbf{s}_i$ at row $i$

The state describes the aircraft alone: it contains no position, no direction and no runway.

| # | Component | Definition | Scale |
|---|---|---|---|
| 1 | Height above airport | $h_i - E$ | 1 km |
| 2 | Ground speed | $v_i = \sqrt{(e_i-e_i^-)^2+(n_i-n_i^-)^2}\,/\,\delta$ | 100 m/s |
| 3 | Vertical rate | $w_i = (h_i-h_i^-)\,/\,\delta$ | 10 m/s |
| 4 | No-motion flag | $m_i = 1$ at the first row of an aircraft (no state before it), else 0 | — |

$(e_i, n_i, h_i)$: position in the airport frame, east and north in m, height above mean sea level;
$(e_i^-, n_i^-, h_i^-)$: the position $\delta = 2$ s before row $i$; $E$: elevation of the airport. At the first row,
$v_i = w_i = 0$. The height is taken above the airport because the altitude words of the vocabulary are above the airport.

## Table 2 — Runway vector $\mathbf{r}_{i,k}$ of candidate runway $k$ at row $i$

The aircraft in the frame of the runway and its height above the published glidepath. The prior reads one runway vector
for each of the $K$ runway ends of the airport, with shared weights and no runway constants.

| # | Component | Definition | Scale |
|---|---|---|---|
| 1 | Distance before threshold | $d_{i,k} = -\Delta\mathbf{p}_{i,k}\cdot\mathbf{u}_k$ | asinh(· / 1 km) |
| 2 | Offset right of final | $y_{i,k} = \Delta p_e\cos\psi_k - \Delta p_n\sin\psi_k$ | asinh(· / 100 m) |
| 3 | Height above threshold | $\Delta h_{i,k} = h_i - z_k$ | 1 km |
| 4 | Direction minus course, sine | $\sin(\chi_i - \psi_k)$ | — |
| 5 | Direction minus course, cosine | $\cos(\chi_i - \psi_k)$ | — |
| 6 | Height above glidepath | $\Delta h_{i,k} - g_k(d_{i,k})$, $\;g_k(d) = \mathrm{TCH}_k + d\tan\gamma_k + d^2/2R_k$ | asinh(· / 100 m) |

$\Delta\mathbf{p}_{i,k} = (e_i - e_k,\, n_i - n_k)$: offset of the aircraft from the threshold of runway $k$;
$\mathbf{u}_k = (\sin\psi_k, \cos\psi_k)$: unit vector along its course; $\psi_k$, $z_k$: course and threshold elevation;
$\mathrm{TCH}_k$, $\gamma_k$: crossing height and angle of its published glidepath; $R_k$: radius of curvature of the
earth along the course; $\chi_i = \operatorname{atan2}(e_i - e_i^-,\, n_i - n_i^-)$: direction of motion, set to 0 in
both direction terms where there is no motion ($m_i = 1$).
