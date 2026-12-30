# Geodesy: WGS84 ↔ ECEF ↔ local ENU

**Question.** Which source backs the closed-form ECEF → geodetic (WGS84) conversion that the thesis
(§3.2 *Frame Transformations*, Eq. `eq:ecef-to-wgs84`) and the code
(`simulation/aerodynamic_model/coordinates_convertor.py`, `ecef_to_geodetic`) use?

| source | file | what it gives |
|---|---|---|
| Bowring, B. R. (1976). Transformation from spatial to geographical coordinates. *Survey Review* 23(181): 323–327. doi:10.1179/sre.1976.23.181.323 | — (paywalled at Taylor & Francis, not open access) | The original closed-form latitude: φ = atan2(Z + e′²b sin³u, p − e²a cos³u), u = atan2(aZ, bp). Cited in the thesis as `bowring1976`. |
| Claessens, S. J. (2019). Efficient transformation from Cartesian to geodetic coordinates. *Computers & Geosciences* 133: 104307. doi:10.1016/j.cageo.2019.104307 | `papers/claessens2019_cartesian_to_geodetic.pdf` (accepted manuscript, Curtin repository, CC BY-NC-ND 4.0) | Restates Bowring's method (Eqs. 34–35, p. 11 of the manuscript) and the height formula of Bowring (1985) (Eq. 36); reformulates it 12–27 % faster. |

**Match with the code.** `ecef_to_geodetic` is Bowring (1976) exactly (Claessens Eqs. 34–35 with W = p).
Its height `h = p / cos φ − N` is the textbook form, not Bowring (1985) `h = p cos φ + Z sin φ − a²/N`
(Claessens Eq. 36), which avoids the division near the poles. Round trip over latitudes −89°…89° and
heights 0–12 km: max error 1.5 µm (checked 2026-11-06).
