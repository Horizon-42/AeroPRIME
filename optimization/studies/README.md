# Optimizer studies

One-off comparison scripts behind the optimizer's design documents. Nothing imports them. Each one writes its own
data file or prints its table; run one from this directory with the thesis environment active, e.g.
`python transport_term_comparison.py --help`.

- `geodetic_vs_reanchored_error.py` — the continuous geodetic dynamics against the per-step re-anchored ENU stepper.
- `transport_term_comparison.py` — the transport terms of the geodetic dynamics (writes `transport_term_comparison_data.json`,
  read by `docs/optimization/transport_term_comparison.zh.html`).
- `fixed_enu_frame_error.py` — the error of one fixed ENU frame over distance.
- `dynamics_comparison_30km.py` — four dynamics formulations over 30 km through `../dynamics_comparison.py` (writes
  `dynamics_comparison_30km_data.json`; `docs/optimization/dynamics_comparison_30km.zh.html` embeds the data).

`collocation_scheme_comparison.py` and `solver_backend_benchmark.py` solved the point-mass optimizer's schemes; they are
archived with them in the thesis repository (2026-11-03).
