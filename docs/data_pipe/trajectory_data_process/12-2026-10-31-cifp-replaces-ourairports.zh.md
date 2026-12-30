# 用 CIFP 替换 OurAirports 的机场与跑道数据（计划，2026-10-31）

## 0 状态

| 项目 | 状态 |
|---|---|
| 核对（本文 §2） | 完成，2026-10-31，读本机 `data/CIFP/CIFP_260806/FAACIFP18` 和 `docs/references/regulation/FAA_NASR_APT_CSV_2026-08-06.zip` |
| 用户决定 | **用 CIFP 替换 OurAirports**（2026-10-31）。2026-11-04：**参考点和标高保持不变**（§5 问题 1、2 因此不用决定） |
| 代码改动 | **完成**（2026-11-04，`06-harvest-reference.md` TD29）：跑道长度、宽度改取 CIFP Runway 记录；配置 `runway-thresholds-v4` 只剩参考点、标高、跑道名单和最低标准；OurAirports 生成器删除 |
| 数据重建 | **不需要**：6 个机场 30 个跑道端，新旧 `load_airport` 除来源标签 `width_source` 外每个字段相同，阈值事件的指纹不变 |
| 参考点换成 FAA ARP | 没有做；要做就要重建 `arrivals/` 和 stage A → D（§3） |

## 1 背景：现在谁提供什么

2026-09-23 起，跑道阈值的位置、标高、航向和 TCH 已经取自 CIFP（`06-harvest-reference.md` TD21）。
OurAirports（`apps/frontend/public/data/common/{airports,runways}.csv`，文件日期 2026-04-02）还提供下面几项，
经 `data_pipe/trajectory_data_process/config/runway_thresholds.json` 进入代码：

| 字段 | 现在的来源 | 谁用它 |
|---|---|---|
| 机场参考点（ARP）经纬度 | OurAirports | 见 §3，影响最大 |
| 机场标高 | OurAirports | `Airport.elevation_msl_m`；two-tier 的高度词以它为零点（ts D58） |
| 跑道名单（哪些跑道端、怎样配对） | OurAirports | `harvest/airports.py` `load_airport` |
| 跑道长度 | OurAirports | `simulation/vocabulary/airport.py`（候选跑道的 `length_m`） |
| 道面 | OurAirports | 下游没有找到使用者 |
| 内移阈值距离 `displaced_threshold_m` | OurAirports | 只有生成器写它（`build_runway_config.py`、`acquisition/runways.py`），没有代码读 |
| 整数度航向 `heading_deg` | OurAirports | 只作 ±1° 的交叉检查（TD21） |
| 跑道宽度 | FAA NASR `APT_RWY.csv` 2026-08-06（不是 OurAirports） | `harvest/airports.py` |

## 2 核对结果

### 2.1 CIFP 的格式：ARINC 424-18，不是 424-23

- CIFP 自带的 Readme（`data/CIFP/CIFP_260319/CIFP Readme 2603.pdf` 第 1 页）写明："The CIFP adheres to ARINC 424-18
  specifications, with exceptions noted forthwith."
- 仓库里只有 424-23 规范（`data/CIFP/ARINC424-23.pdf`）。两版跑道记录（PG）前半段列位相同，后半段不同。
- 按 424-23 的列位读，宽度会读成 `7150` 一类的错值。
- 下表的 424-18 列位是**从数据反推的**，没有 424-18 原文。验证方法：宽度和 NASR 比，30 个跑道端全部一致；
  TCH 的值（45–64 ft）和 Path Point 记录的公布值范围一致。

**机场记录（PA，424-23 §4.1.7.1；PA 的列位与 424-18 一致，已用 6 个机场验证）**

| 列 | 字段 | 例（KRDU） |
|---|---|---|
| 33–41 | ARP 纬度 | `N35523950` |
| 42–51 | ARP 经度 | `W078471490` |
| 57–61 | 机场标高（ft，MSL） | `00435` |
| 28–30 | 最长跑道（百英尺） | `100` |
| 32 | 最长跑道的道面代码 | `H`（硬道面） |

**跑道记录（PG，424-18，列位按数据反推）**

| 列 | 字段 | 例（KRDU RW05L） | 来源说明 |
|---|---|---|---|
| 23–27 | 跑道长度（ft，全长，不扣内移） | `10000` | 与 424-23 相同 |
| 28–31 | 跑道磁方位 | `0540` | 与 424-23 相同 |
| 33–51 | 着陆阈值点经纬度 | — | 已在用（`harvest/cifp.py`） |
| 67–71 | 阈值标高（ft，MSL） | `00367` | 已在用 |
| 72–75 | 内移阈值距离（ft） | `0000` | 与 424-23 相同 |
| 76–77 | TCH（ft） | `57` | **反推**；424-23 这里是别的字段 |
| 78–80 | 跑道宽度（ft） | `150` | **反推**；424-23 是 77–80 四位 |
| 81 | 下滑引导类型（推测：I 为 ILS，R 为 RNAV，D 为无） | `I` | 推测，没有核对 |
| 82–85 | ILS 识别码 | `IGKK` | 推测 |
| 86 | ILS 类别 | `1` | 推测 |

424-23 规范对长度和宽度的定义（§5.57、§5.109）：长度是跑道全长，不扣内移阈值、停止道等；宽度以英尺计，
宽度不一的跑道取最小值；两者都"derived from official government sources"。

### 2.2 和现有配置逐项比较（6 个机场，30 个跑道端）

| 字段 | 结果 |
|---|---|
| 跑道长度 | 30/30 与 OurAirports 一致 |
| 跑道宽度 | 30/30 与 NASR 一致 |
| 内移阈值距离 | 26/30 一致（差 ≤ 1.5 m）。KSTL 30L：CIFP 201 ft（61.3 m），配置 0。没有代码读这个字段，不影响结果 |
| 机场标高 | 4/6 一致。KMSY：CIFP 3 ft，OurAirports 4 ft；KSTL：617 对 618 ft（约 0.3 m） |
| ARP | 差别大，见 §2.3 |
| 逐条跑道的道面 | **CIFP 没有**。NASR `APT_RWY.csv` 有 `SURFACE_TYPE_CODE`（例：KMSY 02/20 为 `CONC`） |

### 2.3 机场参考点（ARP）

ARP = Airport Reference Point，机场参考点，用一个点代表机场的位置。

- **CIFP 的 ARP 就是 FAA 的官方值**：与 NASR `APT_BASE.csv` 的 ARP 相差 0–1 m（6 个机场）。
- **OurAirports 的点不是 FAA 的 ARP**：

| 机场 | OurAirports 到 FAA ARP | FAA ARP 到跑道端平均位置 | OurAirports 到跑道端平均位置 |
|---|---|---|---|
| KAUS | 826 m | 164 m | 711 m |
| KMSY | 544 m | 135 m | 678 m |
| KRDU | 114 m | 259 m | 346 m |
| KSJC | 79 m | 182 m | 212 m |
| KSMF | 20 m | 25 m | 44 m |
| KSTL | 2 m | 27 m | 29 m |

"跑道端平均位置"是该机场所有跑道端 CIFP 阈值点的平均。在 KAUS 和 KMSY，OurAirports 的点离跑道明显更远。
OurAirports 是社区维护的数据，这两个点从哪里来，查不到。

## 3 影响：ARP 进入哪里

`Airport.lat/lon`（`harvest/airports.py` 第 377–380 行）和 `flight_scenarios.runway_target.airport_reference_point`
都读 `runway_thresholds.json` 的 `airports[CODE].lat/lon/elevation_m`。用到它的地方：

| 用途 | 代码 | 换成 FAA ARP 后 |
|---|---|---|
| 下载的空间范围 | `harvest/runner.py` 第 143 行，`bounds_from_radius_km(airport.lat, airport.lon, plan.radius_km)` | 只影响以后的下载 |
| 航迹重建的空间裁剪（默认 30 km） | `harvest/runner.py` 第 299 行 → `harvest/tracks.py` `reconstruct_tracks`（`DEFAULT_CROP_RADIUS_KM = 30.0`） | 只影响以后的下载 |
| **25 km 进场切片的圆心** | `harvest/arrivals.py` 第 150–153 行 → `arrival_segment.truncate_flights` | **每条进场的切片起点会移动**（KAUS、KMSY 移动最多） |
| two-tier 机场坐标系的原点 | `ts_transformer/data/dataset.py` `_airport_reference`、`simulation/vocabulary/airport.py`（`AirportENUFrame`） | 坐标值平移；用这个坐标系的产物全部要重建 |
| two-tier 高度词的零点 E | 机场标高（ts D58） | KMSY、KSTL 的高度词移动约 0.3 m |
| harvest 的计划指纹 | `harvest/runner.py` 第 492–498 行（写入 `airport.lat/lon/elevation_msl_m`） | 指纹改变，旧下载不能续跑 |

**已存航迹够不够用**：已存的航迹是以旧点为圆心、30 km 裁剪的。新圆心离旧点最多 0.83 km（KAUS），
新的 25 km 圆全部落在旧点 25.83 km 以内，小于 30 km。所以**不用重新下载**，从已存的 `tracks/` 重建 `arrivals/` 就够了。
（这是按几何推出的，重建后要核对每个机场的切片数和被排除的条数。）

## 4 计划

### 4.1 代码

1. **解码器**：在 `harvest/cifp.py` 加 PA 记录的读取（ARP、机场标高），并在 PG 记录读取里加长度、宽度
   （424-18 列位）。像 Path Point 那样，每次读取时校验列位：宽度必须是合理值（例如 75–200 ft），
   并写测试，用本文 §2.2 的 30 个跑道端作为固定样本。
2. **`load_airport`**：`Airport.lat/lon/elevation_msl_m` 改取 CIFP PA 记录；跑道长度、宽度改取 PG 记录。
3. **`flight_scenarios.runway_target.airport_reference_point`**：改为与 `load_airport` 同一来源，不再读 JSON。
4. **`runway_thresholds.json`**：去掉改由 CIFP 提供的字段（机场经纬度和标高、跑道的长度、宽度、阈值经纬度和标高、
   内移距离、航向）。留下：跑道名单、`published_minima`（进近图）。schema 版本升级，读取端只认新版本。
5. **`build_runway_config.py` 和 `acquisition/runways.py`**：不再需要从 OurAirports 生成阈值，删除或改写（§5 问题 4）。
6. **two-tier 的跑道长度**：`simulation/vocabulary/airport.py` 改读新来源。

### 4.2 数据重建（在没有 ts 训练任务运行时）

1. 冻结当前 harvest 代（`harvest.generations freeze`），旧 checkpoint 仍能按摘要找到数据（TD23）。
2. 对 5 个训练机场跑 `--evaluate-only`（重建 `arrivals/`），再跑
   `lateral_eligibility.ensure_lateral_pass_roster(...)`（`--evaluate-only` 会删掉这个名单，TD17）。
3. KAUS（`outputs/harvest-heldout/`）同样重建。
4. 比较新旧 arrivals：每个机场的条数、被排除的原因、`entry_time_utc` 的移动量。
5. two-tier：按运行日的划分（`data/day_split_20260924.json`）不变，但信号、标注、闭环句子、执行器参考航迹、
   先验都以新坐标系为准，要按 stage A → B → C/D 的顺序重建。具体范围另定。
6. 优化器、评估：进场切片的起点变了，已有的 `*_states.json` / `*_eval.json` 与新 arrivals 不再对应。

### 4.3 文档

- `06-harvest-reference.md` 加新 ID（CIFP 列位、ARP 来源），`data_pipe/trajectory_data_process/CLAUDE.md` 加一行索引。
- `docs/paper_materials/data_source.md` §2.1、§2.3 改写：OurAirports 不再进入建模。
- `docs/CHANGELOG.md` 记一条。

## 5 要用户决定的问题

2026-11-04 的结果：问题 1、2 不用决定（参考点和标高不变）；问题 3 道面删掉（没有读者）；问题 5 航向交叉检查删掉，改成
"一条跑道的两端编号互为反向"的检查（配置里只剩跑道名单，航向不再有第二个来源）；问题 4 可视化没有改（前端改动要用户许可）。

1. **25 km 圆的圆心**：用 FAA ARP，还是改用别的点（例如各跑道阈值）？论文说"距机场 25 km"时，读者会理解为 ARP。
2. **时间**：重建 arrivals 会使 ts 和 two-tier 的产物失效。放在哪个训练任务之后？
3. **道面**：没有下游使用者。删掉，还是改从 NASR 取？
4. **可视化的跑道多边形**（`apps/frontend/python/preprocess_airports.py` → `runway.geojson`）：也改用 CIFP（两端阈值、
   内移距离、宽度可以算出道面四角），还是暂时保留 OurAirports？可视化不进入建模。
5. **`heading_deg` 交叉检查**：去掉 OurAirports 后它没有来源。改用 PG 记录的磁方位加磁差作检查，还是删掉？

## 6 复现本文的核对

- PA 记录：`grep "^SUSAP KRDUK7A" data/CIFP/CIFP_260806/FAACIFP18`（第 22 列为 `0` 或 `1` 的那条）。
- PG 记录：`grep "^SUSAP KRDUK7G" data/CIFP/CIFP_260806/FAACIFP18`，按 §2.1 的列位切片（Python 下标 = 列号 − 1）。
- NASR：`docs/references/regulation/FAA_NASR_APT_CSV_2026-08-06.zip` 里的 `APT_BASE.csv`（`ICAO_ID`、`LAT_DECIMAL`、`LONG_DECIMAL`、`ELEV`）
  和 `APT_RWY.csv`（`RWY_LEN`、`RWY_WIDTH`、`SURFACE_TYPE_CODE`）。
- 2026-10-31 用的比较脚本放在会话临时目录，已不存在；按上面三条重写即可。
