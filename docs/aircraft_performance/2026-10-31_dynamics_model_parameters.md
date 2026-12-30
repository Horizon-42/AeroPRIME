# 动力学模型能用的机型参数（2026-10-31）

本文列出我们的 3 自由度质点模型**能用**的机型参数，以及每个参数在哪个公开来源里有：OpenAP 2.4、型号合格证数据单
（FAA / EASA TCDS）、FAA 飞机特性数据库（ACD）。用这个模型的有执行器（`learning/ts_transformer/autopilot/`）、
优化器（`optimization/`）和 ts 控制路径。

起因：阻力系数全机队用同一组默认值（`notes/open-items.md` 第一条，用户 2026-10-31："这是巨大 bug"）。本文是修它之前的
清单，不是决定。

标记：
- **Used**：现在用了。
- **Usable**：模型能用，现在没用。
- **—**：这个来源没有。

---

## 1 参数进入模型的位置

运动方程（`docs/paper_materials/executor/point_mass_3dof.md`）：

$$
\dot V = \frac{\delta\,T_{\max} - D}{m} - g\sin\gamma,\qquad
\dot\psi = \frac{g\,n\sin\varphi}{V\cos\gamma},\qquad
\dot\gamma = \frac{g\,(n\cos\varphi - \cos\gamma)}{V}
$$

$$
C_L = \frac{n\,m\,g}{\tfrac12\rho V^2 S},\qquad
D = \tfrac12\rho V^2 S\,C_D,\qquad
C_D = C_{D0} + k\,C_L^2 \;(+\ \text{configuration and stall increments}),\qquad
C_L \le C_{L,\max}
$$

机型参数只从五个地方进入：质量 m、翼面积 S、阻力系数（C_D0、k 和构型增量）、最大升力系数 C_L,max、推力 T_max
（及其下限）。速度限制和参考速度进入执行器的速度律和判官。

## 2 能用的参数

### 2.1 Mass

| Parameter | Symbol | Unit | Enters the model as | OpenAP | TCDS | ACD | Now |
|---|---|---|---|---|---|---|---|
| Maximum allowable landing weight | m_MALW | kg | 飞机质量 m；参考速度按 √(m/MALW) 换算 | `mlw`（称 MLW） | Maximum Weights（landing） | `MALW_lb` | Used（ACD；B737、B739 用波音手册） |
| Maximum take-off weight | m_MTOW | kg | C_L,max 分档；OpenAP 起落架阻力增量的输入 | `mtow` | Maximum Weights（take-off） | `MTOW_lb` | Used（只用于分档） |
| Operating empty weight | m_OEW | kg | 质量下限（参考速度表的 `min_mass`） | `oew` | — | — | Used（部分机型） |

### 2.2 Geometry

| Parameter | Symbol | Unit | Enters the model as | OpenAP | TCDS | ACD | Now |
|---|---|---|---|---|---|---|---|
| Wing reference area | S | m² | 升力、阻力、失速速度 | `wing.area` | EASA TCDS 的 Dimensions 一节（有的打印） | — | Used |
| Wing span | b | m | 展弦比 AR = b²/S：k = 1/(π e AR)；OpenAP 襟翼对 k 的修正 | `wing.span` | EASA TCDS 的 Dimensions 一节（有的打印） | `Wingspan_ft_*` | Usable |
| Engine mount (wing / rear) | — | — | OpenAP 襟翼对 k 的修正系数（翼下 0.0026、尾吊 0.0046 每度） | `engine.mount` | 发动机位置可从型号描述读出 | — | Usable |

### 2.3 Aerodynamics, clean configuration

| Parameter | Symbol | Unit | Enters the model as | OpenAP | TCDS | ACD | Now |
|---|---|---|---|---|---|---|---|
| Zero-lift drag coefficient | C_D0 | – | 阻力 | `drag.cd0`；`dragpolar/*.yml` `clean.cd0` | — | — | **Usable**（现在全机队 0.02） |
| Induced drag factor | k | – | 阻力 | `drag.k`；`clean.k` | — | — | **Usable**（现在全机队 0.04） |
| Oswald efficiency factor | e | – | k = 1/(π e AR)（与 k 二选一） | `drag.e`；`clean.e` | — | — | Usable |

### 2.4 Aerodynamics, landing configuration（flaps and landing gear）

OpenAP 的非干净构型模型 `openap.Drag.nonclean`：
- 襟翼使 C_D0 增加：ΔC_D0,flap = λ_f · (c_f/c)^1.38 · (S_f/S) · sin²δ_f（McCormick 1994）。
- 放起落架时 C_D0 再增加 ΔC_D0,gear（Mair & Birdsall 1996，由 m_MTOW 和 S 算）。
- 襟翼使 k 变小：k' = 1 / (1/k + π · AR · Δe_flap)，Δe_flap = 0.0026 δ_f（翼下发动机）或 0.0046 δ_f（尾吊发动机）（Obert 2009）。

| Parameter | Symbol | Unit | Enters the model as | OpenAP | TCDS | ACD | Now |
|---|---|---|---|---|---|---|---|
| Flap deflection angle | δ_f | ° | 襟翼阻力增量和 k 的修正；构型规则的输出 | —（调用时给） | Control Surface Movements（各档襟翼角度） | — | Usable |
| Flap span ratio | b_f/b | – | （OpenAP 记录，`nonclean` 不用） | `flaps.bf/b` | — | — | — |
| Flap chord ratio | c_f/c | – | 襟翼阻力增量 | `flaps.cf/c` | — | — | Usable |
| Flap area ratio | S_f/S | – | 襟翼阻力增量 | `flaps.Sf/S` | — | — | Usable |
| Flap drag factor | λ_f | – | 襟翼阻力增量 | `flaps.lambda_f` | — | — | Usable |
| Flap type | — | – | （OpenAP 记录，`nonclean` 不用） | `flaps.type` | — | — | — |
| Landing gear drag increment | ΔC_D0,gear | – | 起落架阻力增量 | `drag.gears`（另有由 MTOW、S 算的式子） | — | — | Usable |

### 2.5 Maximum lift

| Parameter | Symbol | Unit | Enters the model as | OpenAP | TCDS | ACD | Now |
|---|---|---|---|---|---|---|---|
| Maximum lift coefficient, landing configuration | C_L,max | – | 失速：C_L ≤ C_L,max；速度下限 | — | — | 可由进近速度反算（见下） | Used（按 MTOW 分档；A320 系列 3.0，由 Airbus VLS 反算） |

三个来源都不直接给 C_L,max。可以由 ACD 的进近速度反算：V_s = V_app / f，C_L,max = 2 m_MALW g / (ρ0 S V_s²)。
f 取多少要定：FAA 进近类别按 1.3 V_SO，现行审定的 V_REF ≥ 1.23 V_SR。A320 系列现在的 3.0 就是这样反算的（f = 1.23）。

### 2.6 Propulsion

| Parameter | Symbol | Unit | Enters the model as | OpenAP | TCDS | ACD | Now |
|---|---|---|---|---|---|---|---|
| Number of engines | n_e | – | T_max = n_e · T_max,e | `engine.number` | Engines | `Num_Engines` | Used |
| Maximum static thrust per engine (sea level, standard day) | T_max,e | N | 推力上限 | 发动机表 `max_thrust` | Engine Limits / Ratings（rated take-off thrust） | — | Used |
| Bypass ratio | λ_BPR | – | 推力随马赫数和高度衰减（OpenAP `Thrust.takeoff`，Bartel & Young 2008） | 发动机表 `bpr` | — | — | **Usable**（现在 T_max 不随速度、高度变化） |
| Idle thrust | T_idle | N | 推力下限 | `Thrust.descent_idle` = 0.07 × 当时可用推力 | — | — | Usable（现在下限是 −0.2 T_max，代替构型阻力和减速板） |
| Maximum continuous thrust | T_MCT | N | 复飞以外的推力上限 | — | Engine Limits（有的打印） | — | Usable |

### 2.7 Speed limits and configuration schedule

| Parameter | Symbol | Unit | Enters the model as | OpenAP | TCDS | ACD | Now |
|---|---|---|---|---|---|---|---|
| Maximum operating speed / Mach | V_MO / M_MO | kt / – | 速度上限 | `vmo` / `mmo` | Airspeed Limits | — | Usable |
| Maximum flap extended speed (per flap setting) | V_FE(δ_f) | kt | 构型规则：速度低于这一档的 V_FE 才放这一档襟翼 | — | Airspeed Limits（VFE，按襟翼档） | — | Usable |
| Maximum landing gear operating / extended speed | V_LO / V_LE | kt | 构型规则：何时放起落架 | — | Airspeed Limits | — | Usable |

### 2.8 Reference speeds

| Parameter | Symbol | Unit | Enters the model as | OpenAP | TCDS | ACD | Now |
|---|---|---|---|---|---|---|---|
| Approach speed at MALW | V_app | kt（IAS） | 场景目标速度、执行器的速度律、判官的速度门；可反算 C_L,max | — | — | `Approach_Speed_knot`（另有 min / max） | Used |

## 3 没有公开来源的参数（模型假设）

| Parameter | Symbol | Value now | Where |
|---|---|---|---|
| Stall drag onset (C_L / C_L,max) | — | 0.9 | `simulation/aircraft/aero_params.py` `stall_threshold` |
| Stall drag increment | k_stall | 0.1 | `simulation/aircraft/aero_params.py` `k_stall` |
| Thrust floor | δ_min | −0.2 | `simulation/aerodynamic_model/actuators.py` |
| Actuator time constants (thrust, bank, load factor) | τ_T, τ_φ, τ_n | 1.5 s、2.0 s、0.8 s | `docs/paper_materials/executor/point_mass_3dof.md` |
| Configuration schedule (when flaps and gear go down) | — | 没有（模型没有构型状态） | — |

## 4 来源里有、但这个模型用不上的参数

- **OpenAP**：机身尺寸、平均气动弦长、后掠角、相对厚度（不进点质量方程）；巡航高度、马赫数、航程、燃油系数、排放
  指数、燃油流量（模型不算燃油）；最大燃油量、升限、座位数；WRAP 的统计量（如 `fa_va_avg` 进近平均空速、
  `ld_v_app` 接地速度）是航班统计，不是机型参数，只能用来核对。
- **TCDS**：重心范围、基准点、平均气动弦长、最大零燃油重量、最大滑行重量、最少机组、座位数、燃油和滑油容量、
  最大使用高度。
- **ACD**：机长、尾高、轮距、主起落架构型、尾流类别、跑道设计组等（机场设计用）。

## 5 各来源覆盖哪些机型

| 来源 | 覆盖 |
|---|---|
| OpenAP 2.4 aircraft 文件 | 37 个机型（模型直接飞其中 36 个；B3XM 不在 ACD 里，不用）。B739 的文件里没有 `drag` 块 |
| OpenAP 2.4 阻力极曲线文件（`dragpolar/`） | 26 个机型。模型直接飞的另 10 个（A19N、A21N、A318、B37M、B39M、B763、B773、CRJ9、E145、E170）由 OpenAP 借同义机型的极曲线 |
| OpenAP 2.4 发动机表 | 426 种发动机 |
| TCDS | 29 个 own 机型的 MTOW、推力已收集；31 个机型的翼面积取自 EASA TCDS（`docs/literature/aircraft_performance/airframe_facts.csv`）。襟翼角度、V_FE、V_LE 还没有收集 |
| FAA ACD 2024-10 | 388 个机型；项目摘录了其中 193 个（`simulation/aircraft/reference_speeds.json`） |

- 29 个 own 机型和 47 个 substitute 机型没有 OpenAP 的阻力和襟翼数据。修阻力时要为它们定规则（例如 substitute 用被借用
  机型的阻力，own 机型用同推进类型的统一值）。这是待决定的事，见 `notes/open-items.md`。
- OpenAP 文件路径：`<site-packages>/openap/data/{aircraft,dragpolar,engine,wrap}/`；项目缓存：
  `simulation/aircraft/openap_aircraft_parameters.json`（`drag`、`flaps`、`engine`、`geometry`、`mass`、`limits` 已经在里面）。
