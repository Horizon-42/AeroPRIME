# geokit — shared geodesy / units

Geodesy + unit constants, imported by every lane. The single source for every length/angle conversion in the
repo — never redefine one downstream. The unit helpers are `kt_to_ms`, `ms_to_kt`, `nm_to_m`; every other factor is a
constant in `geokit.constants` (`FT_M`, `FT_MIN_MS`, …). The helpers no caller used were deleted 2026-11-15.

- **src-layout** (`simulation/geokit/src/geokit/`) because a top-level `simulation/geokit/` dir on sys.path
  (CWD under pytest) would shadow the installed package. Installed editable (`pip install -e`) into the conda
  `aeroviz` env, once per checkout.
- **`geokit.METRES_PER_DEG_LAT` is derived from `WGS84_A·π/180` (111319.4908…), not the old hand-rounded
  `111_320.0`**: the rounded value put a 4.6 ppm seam (~0.11 m at the 25 km ring) between every geokit-derived frame
  and the optimizer's NE frame (`approach_constraints.frame`, the NLP's metric-position normalization). One
  definition, bit-identical everywhere; `metres_per_deg_lon = METRES_PER_DEG_LAT·cos(lat)` (pure cosine). The frontend
  mirror is generated (`apps/frontend/src/generated/geoConstants.json`). The `hermiteSimpsonNormalizedFullTransport`
  scheme's decision state IS these threshold-anchored NE metres — an exact affine change of variables; the defect
  still evaluates the exact geodetic RHS (only the `localEnu` scheme family approximates dynamics in a flat frame).
- **`geokit.ecef`** (numpy, the user 2026-11-20, architecture review 3.2): `ecef_m`, `local_enu_rotation` and
  `curvature_radii` on arrays, the one numeric form of each; the rest of geokit stays plain `math`.
- `geokit.wgs84_curvature_radii` is the **numeric** single source for the tangent scales (`R_M+h`, `(R_N+h)·cosφ`;
  `geokit.ecef.curvature_radii` is its numpy twin for arrays); the casadi RHS in `simulation/aerodynamic_model` and its mirror comment are the symbolic twin. The
  velocity/chart-derivative seam that depends on it: `data_pipe/flight_scenarios/CLAUDE.md`.
