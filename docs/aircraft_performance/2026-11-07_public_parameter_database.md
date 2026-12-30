# 公开机型参数库：字段与来源（2026-11-07）

本文规定一个**可以在 GitHub 公开**的机型参数库：有哪些字段，每个字段从哪个来源取，哪些来源不进库。
库本身是独立仓库 `~/Desktop/studys/aircraft-performance-parameters`（不在 thesis 仓库里）。

依据：
- 许可调查：`docs/literature/aircraft_performance/README.md`，原文条款在
  `docs/literature/aircraft_performance/excerpts/licence_and_scope_clauses.txt`。
- 模型能用的参数：`docs/aircraft_performance/2026-10-31_dynamics_model_parameters.md`。
- 项目已整理的数据：`simulation/aircraft/openap_aircraft_parameters.json`、`simulation/aircraft/performance_index.json`、
  `simulation/aircraft/reference_speeds.json`、`docs/literature/aircraft_performance/airframe_facts*.csv`。

用户的决定（2026-11-07）：
1. `cl_max_landing` 两种 f 值都给：f = 1.23 和 f = 1.3。
2. 襟翼角、V_FE、V_LE、V_LO 还没收集。第一版**留空**发布，字段保留。
3. 范围：**所有已有数据的机型**，不只训练机队。

---

## 1 许可：哪些来源能进库

| 来源 | 许可 | 进库 |
|---|---|---|
| OpenAP 2.6.2 数据（`openap/data/`） | GPL-3.0（`data/LICENSE`）；软件包 LGPL-3.0 | 是。整库因此用 GPL-3.0 |
| Poll–Schumann 参数表（pycontrails 0.63.5，`ps-aircraft-params-20250328.csv`） | Apache-2.0 | 是。保留 LICENSE 和 NOTICE |
| FAA Aircraft Characteristics Database（2024-10） | 美国联邦政府作品 | 是 |
| FAA TCDS | 美国联邦政府作品 | 是（只取数值和页码） |
| EASA TCDS | EASA："Reproduction is authorised, provided the source is acknowledged" | 是（注明出处） |
| 厂商手册、数据单（Airbus、Boeing、Bombardier 等） | 文档有著作权 | 只取**数值**、页码和链接。**不放原文引文** |
| 百科类书籍（Donald 1997、Gunston 1980） | 书有著作权 | 只取 3 个翼面积数值加引用（BE40、FA10、FA50），README 里标出 |
| BADA 3 / 4 | 保密 | **否** |
| EASA ANP | 未经同意不得发布 | **否** |
| EUROCONTROL APD | 需版权许可 | **否**。`reference_speeds.json` 里的 `corroboration: eurocontrol_apd` 不导出 |
| ICAO 发动机排放数据库 | EASA 注明出处即可 | 第一版**不进**。项目里发动机到机型的对应表借用了 ANP 和 APD，不能公开；以后从 TCDS 重新对应 |

## 2 数据格式

**长表** `data/parameters.csv`，一行一个数值。同一机型同一字段可以有多个来源，各占一行：

`typecode, field, value, unit, source_id, locator, derived, note`

- `locator`：页码或章节，或 OpenAP 的文件路径。
- `derived`：`yes` 表示本库计算出的值（单位换算不算推导）。
- `note`：只写本库的说明，不抄原文。

**宽表** `data/recommended.csv`：每个机型每个字段一个值，按第 3 节的优先顺序选出，并带 `<field>_source` 列。

**来源表** `data/sources.csv`：`source_id, title, publisher, revision, url, retrieved, sha256, licence`。

**替代表** `data/substitutions.csv`：`typecode, substitute, origin, basis`。`origin` 是 `openap`、
`poll_schumann` 或 `thesis_analysis`。

## 3 字段和来源优先顺序

"→" 左边优先。

| 字段 | 单位 | 来源（优先顺序） |
|---|---|---|
| `manufacturer`、`model` | – | FAA ACD → OpenAP → Poll–Schumann |
| `aircraft_class`（固定翼 / 旋翼） | – | FAA ACD |
| `propulsion_class`（Jet / Turboprop / Piston） | – | FAA ACD |
| `mlw_kg` 最大着陆重量 | kg | 项目整理（只在 ACD 有错或缺值时才有，例：B739 的 ACD MALW 是 32,386 kg，用 Boeing ACAP 的 71,350 kg） → FAA ACD → OpenAP → Poll–Schumann |
| `mtow_kg` 最大起飞重量 | kg | 项目整理（只在 ACD 自相矛盾时才有） → FAA ACD → OpenAP → Poll–Schumann |
| `oew_kg` 使用空重 | kg | 项目整理 → OpenAP → Poll–Schumann（`OEM_i_kg`） |
| `wing_area_m2` 翼面积 S | m² | 项目整理（TCDS、厂商、书） → OpenAP → Poll–Schumann |
| `wing_span_m` 翼展（不含翼梢小翼） | m | FAA ACD → OpenAP → Poll–Schumann |
| `wing_span_winglets_m` 翼展（含翼梢小翼） | m | FAA ACD |
| `engine_mount` | – | OpenAP |
| `cd0`、`k`、`oswald_e` | – | OpenAP（`dragpolar/` → `aircraft/` 的 `drag` 块） |
| `cd0_gear` | – | OpenAP |
| `flap_cf_c`、`flap_sf_s`、`flap_lambda_f` | – | OpenAP |
| `flap_angles_deg`、`vfe_kt`、`vle_kt`、`vlo_kt` | °、kt | 第一版留空 |
| `cl_max_landing_f123`、`cl_max_landing_f130` | – | 本库推导（第 4 节） |
| `n_engines` | – | FAA ACD → 项目整理 → OpenAP → Poll–Schumann |
| `engine_model` | – | 项目整理（TCDS） → OpenAP 默认发动机 |
| `takeoff_thrust_kN_each`（喷气） | kN | 项目整理（发动机 TCDS） → OpenAP 发动机表 → Poll–Schumann（F₀₀ / n，推导） |
| `takeoff_power_kW_each`（螺旋桨） | kW | 项目整理（TCDS） |
| `bpr` | – | OpenAP 发动机表 → Poll–Schumann |
| `vmo_kt` | kt | OpenAP |
| `mmo` | – | OpenAP → Poll–Schumann |
| `approach_speed_kt`（及 `_min`、`_max`） | kt IAS | FAA ACD |

Poll–Schumann 的阻力参数（ψ₀、δ₂ 等）是它自己的模型参数。C_D0 = C_f(Re)·ψ₀ 依赖雷诺数，换成一个 C_D0 就是
近似。所以第一版只放它的原生值（`ps_psi0` 等不进宽表），**不换算成 cd0、k**。

## 4 推导字段：`cl_max_landing`

$$
V_s = V_{app} / f,\qquad C_{L,\max} = \frac{2\,m_{MLW}\,g}{\rho_0\,S\,V_s^2}
$$

- V_app：FAA ACD `Approach_Speed_knot`（MALW 下的进近速度，IAS）。
- m_MLW、S：宽表里选出的值。
- ρ0 = 1.225 kg/m³，g = 9.80665 m/s²，1 kt = 0.514444 m/s。
- f = 1.23（现行审定 V_REF ≥ 1.23 V_SR）和 f = 1.3（FAA 进近类别 1.3 V_SO）各给一列。
- **近似（写进 README）**：IAS 当作海平面 EAS，不做位置误差和压缩性修正。
- 三个输入缺一个，这个机型就没有这两个字段。

## 5 不进库的内容

- BADA、ANP、APD 的任何数值（第 1 节）。
- 原文引文：`airframe_excerpts/`、`airframe_facts*.csv` 的 `*_quote` 列和 `notes` 列。
- 模型假设（失速阈值 0.9、k_stall 0.1、推力下限 −0.2、作动器时间常数）：不是机型数据。
- 身份数据（`aircraft_id_lookup.json`、`faa_aircraft_identity.json`、`icao_doc8643.json`）：许可未核实。
- `performance_index.json` 的 `exclude` 决定和 thesis 的训练航班数：只和本项目有关。

## 6 介绍页

仓库带一个静态页面（`site/`），可以挂在 GitHub Pages 上。页面说明字段、来源和许可，并能按机型查看数值。
推到 GitHub 之前要先问用户。
