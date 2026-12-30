# 数据来源（Data sources）

本文说明论文用到的三类外部数据：ADS-B 轨迹、机场与程序数据、飞机身份与动力学参数。
每一类都列出来源、版本、用途，以及代码和文档的位置。

写法约定：
- 说明用中文。**论文里可以直接用的来源信息用英文**，放在 "Source (EN)" 一栏或 "Suggested text" 段。
- 路径都相对仓库根目录。`data/` 和 `apps/frontend/public/data/` 不入 git，只在本机或 工作站 上。
- **bib 键**指 `docs/literature_review/related_work_official.bib` 里的条目。
- 数字的读取日期是 2026-10-30，读自本机（Mac）的文件，除非另有说明。

---

## 0 一览

| 类别 | 数据 | 版本 / 日期 | 进入建模？ | 节 |
|---|---|---|---|---|
| 轨迹 | OpenSky 历史库的 ADS-B 状态向量 | 2026-05-01 → 07-22，08-22 → 09-22（训练机场）；KAUS 07-29 → 09-27（留出测试） | 是 | §1 |
| 机场 / 程序 | FAA CIFP（ARINC 424） | AIRAC 2608（2026-08-06） | 是 | §2.1 |
| 机场 / 程序 | FAA d-TPP 进近图（RNAV (GPS)） | 五个训练机场 2026-04-16 → 05-14 周期；KAUS d-TPP 2609 | 是（只取决断高度） | §2.2 |
| 机场 / 程序 | OurAirports `airports.csv` / `runways.csv` | 文件日期 2026-04-02 | 是（只取机场参考点和标高） | §2.3 |
| 机场 / 程序 | FAA NASR `APT_RWY.csv` | 2026-08-06 | **否**，只作 CIFP 跑道长度、宽度解码的核对样本 | §2.4 |
| 机场 / 气象 | IEM 存档的 ASOS / METAR | 与轨迹同期 | 只用于评估（风修正） | §2.5 |
| 机场 / 障碍 | FAA Digital Obstacle File（DOF） | 2026-04-12 | **否**，只用于可视化 | §2.6 |
| 机场 / 地形 | USGS The National Map（DEM、LiDAR 点云） | KRDU DEM 2025-05-07 | **否**，只用于可视化 | §2.7 |
| 机场 / 管制 | FAA MVA 图（AIXM 5.1） | 下载于 2026-09-26 / 09-27 | **否**（只有已归档的 v3 代码读过） | §2.8 |
| 飞机身份 | FAA 注册库、ICAO Doc 8643、OpenSky 飞机库 | 2026-09-22 / 2026-07-10 / 2026-06 | 是 | §3.2 |
| 飞机性能 | OpenAP 2.4 | 缓存生成于 2026-07-28 | 是 | §3.1、§3.3 |
| 飞机性能 | FAA Aircraft Characteristics Database；型号合格证数据单、厂家文件等 | ACD 2024-10；机体资料 2026-09-23 / 11-01 收集 | 是 | §3.1、§3.3 |

---

## 1 ADS-B 轨迹

### 1.1 来源

- **数据库**：OpenSky Network 的历史数据库，通过 Trino 接口查询。客户端是 `pyopensky`（`pyopensky.trino.Trino`）。
  - 以前用 `traffic` 库包装同一个客户端。因为 `traffic` 不支持 pandas 3，现在改为直接用 `pyopensky`（原因写在 `data_pipe/trajectory_data_process/acquisition/opensky_history.py` 的模块说明里）。
- **取的字段**（状态向量，state vector）：`time, icao24, lat, lon, velocity, heading, vertrate, callsign, onground, baroaltitude, geoaltitude`，下载时再加 `lastposupdate, lastcontact`（位置自己的时钟）。
  - `geoaltitude` 是必需的。它是 GNSS 高度，基准是 WGS84 椭球（HAE），不是平均海平面（MSL）。见 §4。
  - 状态向量**没有空速和真航向**。所以评估时用地面风把地速换成空速的近似（§2.5）。
- **补充元数据**：`data_pipe/trajectory_data_process/backfill_adsb_metadata.py` 另取地速和 operational status 消息（含 `geometricverticalaccuracy`），写到旁路数据集，不改原轨迹。

### 1.2 范围

| 项目 | 值 | 出处 |
|---|---|---|
| 训练机场 | KMSY、KRDU、KSJC、KSMF、KSTL | `data_pipe/trajectory_data_process/config/runway_thresholds.json` |
| 训练数据的着陆时间 | 2026-05-01 → 07-22（约 6/1–6/26 无数据）+ 2026-08-22 → 09-22 | `docs/data_pipe/trajectory_data_process/11-2026-09-23-merge-new-data.zh.md` |
| 当前训练数据量 | 72,574 条进场，其中 72,247 条可用（train 50,693 / val 10,635 / test 10,919，种子 1337） | 根目录 `CLAUDE.md` Open Items |
| 留出测试机场 | KAUS，2026-07-29 → 09-27，单独放在 `outputs/harvest-heldout/` | `docs/data_pipe/trajectory_data_process/06-harvest-reference.md` TD27 |
| two-tier 数据集 | 按运行日划分，90 天；统计见 `dataset_table.md` | `docs/paper_materials/dataset_table.md` |

### 1.3 从原始数据到模型输入

```
OpenSky 历史库 ──pyopensky──► 下载（fetch）──► 重建航迹（reconstruct）──► 分配跑道（assign，每条航迹一条跑道）
    └► tracks/manifest.json（所有结果，HAE）
          └► arrivals/manifest.json（25 km 进场切片，模型输入）
                ├► flight_scenarios（HAE → MSL，§4）→ 优化器 / 评估
                └► ts_transformer（训练与预测）
```

| 步骤 | 代码 | 文档 |
|---|---|---|
| 查询 OpenSky | `data_pipe/trajectory_data_process/acquisition/opensky_history.py` | `docs/data_pipe/trajectory_data_process/05-opensky-trino-database-visual-guide.html`、`06-data-formats-trino-to-czml.md` |
| 下载流水线（CLI） | `data_pipe/trajectory_data_process/harvest/__main__.py`（`./py -m trajectory_data_process.harvest --airport KRDU`） | `data_pipe/trajectory_data_process/CLAUDE.md`、`docs/data_pipe/trajectory_data_process/06-harvest-reference.md` |
| 重建航迹（切成连续航迹、着陆结束于持续的地面段） | `data_pipe/trajectory_data_process/harvest/tracks.py` | `docs/data_pipe/trajectory_data_process/08-landing-detection-methodology-and-validation.md`、`06-harvest-reference.md` TD7 |
| 分入四类结果（已分配、有歧义、无法分配、非着陆） | `data_pipe/trajectory_data_process/harvest/classify.py` | `06-harvest-reference.md` TD4 |
| 高度异常修复（读取时做，不改存储） | `data_pipe/trajectory_data_process/harvest/altitude_filter.py` | `06-harvest-reference.md` TD10–TD14 |
| 25 km 进场切片 | `data_pipe/trajectory_data_process/arrival_segment.py`、`harvest/arrivals.py` | `06-harvest-reference.md` TD15–TD16 |
| 跑道分配（几何） | `simulation/final_approach/assign.py`、`simulation/final_approach/frame.py` | `simulation/final_approach/CLAUDE.md` |
| GNSS 高度的完整性检查 | — | `docs/data_pipe/trajectory_data_process/09-geoaltitude-state-vector-integrity-audit.md` |
| 合并新下载、冻结旧数据 | `data_pipe/trajectory_data_process/harvest/merge.py`、`harvest/generations.py` | `docs/data_pipe/trajectory_data_process/11-2026-09-23-merge-new-data.zh.md` |

### 1.4 可引用的文献

| 用途 | Source (EN) | bib 键 | 本地 PDF |
|---|---|---|---|
| 数据来源 OpenSky（必引） | M. Schäfer, M. Strohmeier, V. Lenders, I. Martinovic, M. Wilhelm, "Bringing up OpenSky: A Large-scale ADS-B Sensor Network for Research," *Proc. IPSN 2014*, pp. 83–94. DOI 10.1109/IPSN.2014.6846743 | `schafer2014opensky` | `docs/literature/aviation/ads_b/papers/Schafer2014_Bringing_Up_OpenSky_IPSN.pdf` |
| ADS-B 的起源与消息格式 | J. Sun, *The 1090 Megahertz Riddle: A Guide to Decoding Mode S and ADS-B Signals*, 2nd ed., TU Delft OPEN Publishing, 2021. DOI 10.34641/mg.11 | `sun2021riddle` | `docs/literature/aviation/ads_b/papers/Sun2021_1090_Megahertz_Riddle_2nd_ed.pdf` |
| ADS-B 系统的官方说明 | FAA, *Advisory Circular AC 90-114B, Automatic Dependent Surveillance-Broadcast Operations*, 30 Dec 2019 | `faa2019ac90114b` | `docs/literature/aviation/ads_b/official/FAA_AC_90-114B_ADS-B_Operations.pdf` |
| `traffic` 库（只在确实用到时引） | X. Olive, "traffic, a toolbox for processing and analysing air traffic data," *JOSS* 4(39):1518, 2019. DOI 10.21105/joss.01518 | `olive2019traffic` | `docs/literature/aviation/ads_b/papers/Olive2019_traffic_toolbox_JOSS.pdf` |

Sun 2021 里与本文最相关的章节：第 1 章 1.5 节（第 19 页，起源与三种候选链路）、第 3 章（第 35 页起，消息结构）、第 7 章 7.2 节（GNSS 高度与气压高度之差）、第 9 章（不确定度）。

**注意**：下载器用的是 `pyopensky`，它没有专门的论文。不要写成"使用 traffic 库下载"。

### 1.5 Suggested text

> Arrival trajectories were obtained from the historical database of the OpenSky Network [schafer2014opensky], a
> crowd-sourced network of ground receivers of 1090 MHz Mode S / ADS-B signals [sun2021riddle, faa2019ac90114b]. State
> vectors (position, geometric and barometric altitude, ground speed, track and vertical rate) were queried through
> the `pyopensky` Trino client for five U.S. airports (KMSY, KRDU, KSJC, KSMF, KSTL) over landing dates from 1 May to
> 22 July 2026 and from 22 August to 22 September 2026; KAUS (29 July to 27 September 2026) was kept as a held-out test
> airport. The geometric altitude reported by ADS-B is height above the WGS 84 ellipsoid and was converted to mean sea
> level with the geoid separation published for each runway threshold in the FAA CIFP.

---

## 2 机场与程序数据

### 2.1 FAA CIFP（ARINC 424）——跑道阈值、下滑道、程序

- **是什么**：FAA 发布的编码仪表飞行程序（Coded Instrument Flight Procedures），ARINC 424 定长记录格式，每 28 天一个 AIRAC 周期。
- **版本**：
  - 下载流水线和评估用 **AIRAC 2608**：`data/CIFP/CIFP_260806/FAACIFP18`（唯一的默认值是 `data_roots.CIFP_ROOT`）。
  - 可视化的程序图层和航点查询：已有的程序文档是 2603（`data/CIFP/CIFP_260319/`，含官方说明 `CIFP Readme 2603.pdf`）生成的；
    2026-11-20 起它们的默认周期也是 2608，重新生成后才是 2608（没有重建，用户决定）。
  - 格式规范：`data/CIFP/ARINC424-23.pdf`。
  - 新一期用 `./py -m airport_data.download_cifp --cycle <YYMMDD>` 整包下载解压（2026-11-20 起；2608 当初是手动只解了 `FAACIFP18` 和 Readme，缺 `IN_CIFP.txt`）。
- **取什么**：
  - **Path Point 记录**（每个 LPV 进近）：着陆阈值点（LTP）位置、HAE 与 MSL 两种高度、下滑角、阈值处横向航道宽度、阈值穿越高度（TCH）。
  - **Runway 记录**：没有 LPV 的跑道端，其 LTP 位置和标高从这里取；每个跑道端的跑道长度和宽度也从这里取（2026-11-04 起）。CIFP 是 ARINC 424-18 格式，宽度在第 78–80 列（按数据反推，与 NASR 30/30 一致）。
  - **跑道航向**：用两端 Runway 记录的连线算，不用 OurAirports 的整数度（最多差 0.45°）。
  - **大地水准面差距 N = HAE − MSL**：由同一点的 HAE / MSL 对得到，用于 §4 的基准换算。
  - **候选跑道**：two-tier 模型的候选跑道就是有公布垂直引导（LPV，或没有 LPV 时的 LNAV/VNAV）的跑道端。
- **为什么不用 OurAirports 的跑道端**：KSMF 35R 的 OurAirports 跑道端横向偏了 39.4 m，导致这条跑道的进场全部被判横向不合格。
- **CIFP 不含最低标准**：决断高度要从进近图读（§2.2）。

| 内容 | 代码 | 文档 |
|---|---|---|
| Path Point / Runway 记录解码 | `data_pipe/trajectory_data_process/harvest/cifp.py` | `06-harvest-reference.md` TD9、TD21 |
| 机场与跑道（两种高度基准） | `data_pipe/trajectory_data_process/harvest/airports.py`（`load_airport`） | 同上 |
| two-tier 的候选跑道 | `simulation/vocabulary/airport.py` | `ts_transformer/CLAUDE.md` |
| 可视化程序（ARINC 424 子集） | `data_pipe/airport_data/cifp_parser.py`、`preprocess_procedures.py`、`faa_fix_lookup.py` | `docs/apps/frontend/10-rnav-procedure-parsing-visualization-pipeline.md`、`33-cifp-transition-altitude-misparse-postmortem.md` |
| 为什么阈值以 CIFP 为准 | — | 记忆 `project_cifp_threshold_authority` |

Source (EN)：*Federal Aviation Administration, Coded Instrument Flight Procedures (CIFP), AIRAC cycle 2608 (effective 6 August 2026), ARINC 424 format.* Format: *ARINC Specification 424-23, Navigation System Data Base.*（这两条还不在 bib 里。）

### 2.2 FAA d-TPP 进近图——决断高度

- **是什么**：FAA 数字终端程序出版物（Digital Terminal Procedures Publication, d-TPP）里的 RNAV (GPS) 进近图 PDF。
- **取什么**：每个跑道端的决断高度（DA，ft MSL）、它高于接地区标高的高度、接地区标高、程序名、修订号、图的生效期。只读 RNAV (GPS) 图；RNAV (RNP) Z 图是 RNP AR 最低标准，本数据集的机队不飞。
- **版本**：五个训练机场的图生效期是 "16 APR 2026 to 14 MAY 2026"；KAUS 用 d-TPP 2609。
- **只读一次**：`extract_approach_minima.py` 把图上的数字写进 `runway_thresholds.json` 的 `published_minima`；下载、训练、优化时都不解析 PDF。
- **注意**：图上印的高度是高于**接地区**，不是高于阈值。两者最多差 7.3 m。用 `Runway.decision_height_above_threshold_m`。

| 内容 | 代码 / 数据 | 文档 |
|---|---|---|
| 下载进近图 | `data_pipe/airport_data/download_faa_rnav_charts.py` → `data/RNAV_CHARTS/<ICAO>/` | — |
| 读取最低标准 | `data_pipe/trajectory_data_process/extract_approach_minima.py` | `06-harvest-reference.md` TD20 |
| 消费方 | `data_pipe/trajectory_data_process/harvest/approach_minima.py` | 同上 |
| 怎样读 RNAV (GPS) 进近图 | — | `docs/apps/frontend/34-how-to-read-rnav-gps-approach.zh.html` |

Source (EN)：*Federal Aviation Administration, Digital Terminal Procedures Publication (d-TPP), RNAV (GPS) instrument approach procedure charts, chart cycle effective 16 April – 14 May 2026.*

### 2.3 OurAirports——机场参考点、标高、跑道名单

- **是什么**：开放的机场数据集，`airports.csv` 和 `runways.csv`（https://ourairports.com/data/）。本机文件日期 2026-04-02，在 `apps/frontend/public/data/common/`。
- **现在只取**：机场参考点（经纬度）和机场标高（2026-11-04 用户决定保持不变）。参考点是 25 km 进场切片的圆心，也是 two-tier 坐标系的原点；它离 FAA 官方 ARP 最多 826 m（KAUS），训练机场最多 544 m（KMSY）。论文写"距机场 25 km"时要说明圆心是这个点。
- **不再取**：阈值位置、跑道航向（2026-09-23 起）；跑道长度、道面、内移阈值距离（2026-11-04 起）。跑道名单（哪些跑道端存在、怎么配对）和最低标准仍写在 `runway_thresholds.json`，但已不来自 OurAirports 的生成器（生成器已删除）。
- **可视化**：`runway.geojson`（跑道多边形）也从它生成。

| 内容 | 代码 | 文档 |
|---|---|---|
| 机场参考点（OurAirports 2026-04-02 的值，固定在配置里，生成脚本 `acquisition/airports.py` 已删除） | `data_pipe/trajectory_data_process/config/runway_thresholds.json` | `06-harvest-reference.md` TD29 |
| 配置里只剩参考点、跑道名单、最低标准 | `data_pipe/trajectory_data_process/config/runway_thresholds.json` | `06-harvest-reference.md` TD29 |
| 可视化跑道 | `data_pipe/airport_data/preprocess_airports.py` | `docs/apps/frontend/02-runway-layer.md` |

Source (EN)：*OurAirports open data (airports.csv, runways.csv), https://ourairports.com/data/, retrieved April 2026.*

### 2.4 FAA NASR——跑道宽度

- **是什么**：FAA 国家空域系统资源（NASR）的机场数据 CSV，`APT_RWY.csv`。
- **版本**：2026-08-06（`docs/references/regulation/FAA_NASR_APT_CSV_2026-08-06.zip`）。
- **取什么**：2026-11-04 起不进入建模。它的跑道长度和宽度是 CIFP Runway 记录解码的测试样本（30 个跑道端，`harvest/tests/test_approach_verticals.py`）。此前跑道宽度取自它，数值与 CIFP 逐个相同。

Source (EN)：*Federal Aviation Administration, National Airspace System Resources (NASR) subscription, airport data CSV (APT_RWY.csv), effective 6 August 2026.*

### 2.5 IEM ASOS / METAR——地面风

- **是什么**：Iowa Environmental Mesonet（IEM）存档的 ASOS / METAR 报告（例行和特殊报），含真风向、风速、阵风，UTC 时间。
- **用途**：只用于评估。ADS-B 只有地速，评估的速度门限要的是空速，所以用地面风修正。没有风数据时就用地速判。
- **位置**：`data/metar/<ICAO>/asos_<start>_<end>.csv`（原样保存）+ `.provenance.json`（URL、下载时间、条数）。在 工作站 上。

| 内容 | 代码 | 文档 |
|---|---|---|
| 下载 | `data_pipe/trajectory_data_process/metar/fetch_iem_asos.py` | `docs/data_pipe/trajectory_data_process/02-metar-qnh-time-matching.md` |
| 使用 | `simulation/judge/wind.py`（`judge.wind`） | `simulation/judge/CLAUDE.md` |

Source (EN)：*Iowa Environmental Mesonet (IEM), ASOS/METAR archive, https://mesonet.agron.iastate.edu/.*

### 2.6 FAA Digital Obstacle File（DOF）——障碍物（只用于可视化）

- **是什么**：FAA 航空信息服务处发布的人工障碍物数据（塔、风机、建筑、烟囱等），WGS84 坐标，高度以英尺计（AGL 和 AMSL），每 56 天更新。
- **版本**：currency date 2026-04-12，`data/DOF/DOF_260412/`（官方格式说明 `DOF_README.pdf`）。
- **用途**：只在 AeroViz-4D 可视化里画机场 20 km 内的障碍物。**下载流水线、优化器、two-tier 模型都不读它**（2026-10-30 在这些代码里检索 DOF / obstacle 没有用到）。

| 内容 | 代码 | 文档 |
|---|---|---|
| 解析与筛选 | `data_pipe/airport_data/preprocess_obstacles.py` | `data/DOF/README.md` |

Source (EN)：*Federal Aviation Administration, Digital Obstacle File (DOF), currency date 12 April 2026.*

### 2.7 USGS 地形（只用于可视化）

- **是什么**：USGS The National Map（TNM）的高程数据。两种：
  - DEM GeoTIFF（裸地高程），如 KRDU 的 `USGS_13_n36w079_20250507.tif`（1/3 角秒，NAD83，米）。
  - LiDAR 点云（LPC）LAZ 文件，栅格化成 2 m 的地表模型（DSM），Z 从英尺换算到米。
- **用途**：只用于可视化的机场本地地形。**不进入建模**。
- **已知问题**：本地地形与飞机 CZML 之间约有 33 m 的高度基准差（见 `notes/open-items.md` "Viewer"）。
- Proposal 写过要用 USGS DEM 作评估数据；实际评估没有用。

| 内容 | 代码 | 文档 |
|---|---|---|
| 转换为本地高度图 | `data_pipe/airport_data/preprocess_usgs_tnm_terrain.py` | `docs/apps/frontend/26-usgs-tnm-local-terrain.md`、`24-airport-local-heightmap-terrain.md` |

Source (EN)：*U.S. Geological Survey, The National Map, 1/3 arc-second DEM and Lidar Point Cloud (LPC).*

### 2.8 FAA 最低引导高度（MVA）图（当前不进入建模）

- **是什么**：FAA 发布的各终端管制区 MVA 图，AIXM 5.1 XML + PDF，高度以英尺 MSL 计。每个设施两张图：FUS3（正常运行，3 海里障碍缓冲）和 FUS5（降级模式，5 海里）。文件里没有生效日期。
- **版本**：`data/MVA/2026-09-26/`（五个训练机场：MSY、RDU、NCT 含 KSJC 和 KSMF、T75）；`data/MVA/2026-09-27/` 增加 AUS。两个目录在 工作站 上，本机没有；`download.sh` 可重新下载。
- **用途**：只有已归档的 two-tier v3 代码（不在本仓库）读过。当前代码只保留了路径常量 `MVA_ROOT`（`learning/ts_transformer/repo_layout.py`）。
- **文档**：`docs/literature/minimum_vectoring_altitude/README.md`（来源、日期、AIXM 结构）。

---

## 3 飞机身份与动力学参数

ADS-B 只给出飞机的 ICAO24 地址，不给机型。所以要分两步：
1. **身份**：由 ICAO24 得到 ICAO Doc 8643 机型代码（§3.2）。
2. **动力学参数**：由机型代码得到执行器要用的参数（§3.3）。

如果一个机型没有动力学参数，它**不会被当作别的机型飞**。以前默认当 A320 飞，这个做法已经去掉。
现在这类航班直接排除，排除原因写进数据集，在 `signals.json` 的 `without_dynamics` 字段里。

### 3.1 机型统计

本节的数字说明：
- 来源是 B21 prior 用的数据集 `4dTrajectory/outputs/POOLED/instruction_language/v19_20261014`，在 工作站 上，2026-10-31 读取。
- 航班名单是这个数据集的（它按 sha256 `6427f28d…` 的性能索引建成）。分类按 2026-11-01 重建的
  `simulation/aircraft/performance_index.json`（sha256 `fc5b67d7…`）计算，2026-11-01 读取。两版索引的排除决定相同，
  所以各行的航班名单不变，只有 own 和 substitute 之间的分界变了。
- test 划分是封存的，不统计。
- 论文用表（只列能飞的机型）：`docs/paper_materials/aircraft_types_table.tex`，标签 `tab:aircraft-types`。

**表 3-1　各数据源的机型数**

| 数据源 | 版本 | 机型数 | 在本文的作用 |
|---|---|---:|---|
| ICAO Doc 8643 | 2026-07-10 | 2,612 个机型代码 | 统一的机型代码。所有输出的代码都在其中 |
| FAA Releasable Aircraft Database（注册库） | 2026-09-22 | 316,900 个 ICAO24，其中 238,062 个解析到机型 | ICAO24 → 机型 |
| OpenAP 2.4 | 缓存生成于 2026-07-28 | 58 个：37 个有自己的模型，21 个是"同义机型"（借用别的机型的数据） | 原生机型的翼面积和装机推力 |
| FAA Aircraft Characteristics Database（ACD） | 2024-10 | 388 个（其中 385 个有进近速度） | 进近速度；最大允许着陆重量（MALW） |
| 性能索引 `performance_index.json` | 2026-11-01 重建 | 209 个：own 56、substitute 27、exclude 126 | 没有 OpenAP 原生模型的机型，每个机型一个决定：own / substitute / exclude（§3.3） |

**OpenAP 和 ACD 的关系**
- OpenAP 的 58 个机型中，57 个也在 ACD 里。只有 B3XM（737 MAX 10）不在。
- 模型要求每个原生机型都有 ACD 进近速度。所以 B3XM 不用。
- 结果是模型直接飞 36 个 OpenAP 机型。另有一个手调预设 C172。原生机型共 37 个。
- 21 个同义机型不直接用 OpenAP 借来的数据。它们和其他非 OpenAP 机型一样，由性能索引逐个决定。

**表 3-2　训练集（train 划分）里的机型，按动力学参数的来源分**

"进入训练"指进入 prior 闭环训练数据的航班（`closed_loop/train_4s.npz`，Δ = 4 s）。

| 动力学参数的来源 | 机型数 | 其中在 ACD 里 | train 航班 | 进入训练的航班 |
|---|---:|---:|---:|---:|
| OpenAP 原生模型（A320、B77W 用手调预设） | 28 | 28 | 32,066 | 31,895 |
| 手调预设 C172 | 1 | 1 | 131 | 115 |
| own：自己的参数 | 54 | 54 | 7,779 | 7,732 |
| substitute：借一个原生机型的参数 | 22 | 22 | 787 | 784 |
| **小计：有动力学参数** | **105** | **105** | **40,763** | **40,526** |
| 排除：螺旋桨飞机（用户 2026-09-23 决定） | 73 | 73 | 3,092 | 0 |
| 排除：ACD 里没有，所以没有进近速度 | 20 | 0 | 219 | 0 |
| 排除：旋翼机、军机 | 11 | 3 | 33 | 0 |
| 排除：找不到同类的原生机型（SF50） | 1 | 1 | 60 | 0 |
| 排除：性能索引里没有这一行 | 8 | 6 | 9 | 0 |
| **小计：排除** | **113** | **83** | **3,413** | **0** |
| 识别不出机型 | — | — | 527 | 0 |
| **合计** | **218** | **188** | **44,703** | **40,526** |

说明：
- 有动力学参数的航班是 40,763 条，进入训练的是 40,526 条。少了 237 条，这些航班在标注阶段或闭环阶段被拒绝。
- 把 train、select、val 三个划分合在一起，共有 235 个机型。另有 729 条航班识别不出机型。

**没有 OpenAP 原生模型的机型和 ACD 的关系**

训练集里有 218 个机型。其中 28 个有 OpenAP 原生模型，其余 190 个没有。这 190 个机型的情况如下：
- **160 个在 ACD 里，30 个不在。**
- **不在 ACD 里的机型都不飞。** 对这类机型来说，ACD 是进近速度的唯一来源。不在 ACD 的 30 个机型分三种：
  - 20 个因为没有进近速度被排除；
  - 8 个是旋翼机或军机；
  - 2 个是性能索引里没有的机型。
- **在 ACD 里，也不一定能飞。** ACD 只给出进近速度和 MALW，不给出翼面积和装机推力。这两个数有两种来源：
  - **own**（54 个机型）：质量、翼面积、推力三个数都有可靠资料，就用本机参数（用户 2026-11-01 决定，没有失速余量的
    附加条件）。资料来源见 §3.3；
  - **substitute**（22 个机型）：找不到可靠的翼面积，整套借用一个原生机型的参数。选法：同推进类型、同 FAA 进近类别，
    进近速度和推重比最接近。GLF5 是 OpenAP 自己的同义机型，保留它借的 GLF6。
- 螺旋桨飞机有 73 个机型，全部在 ACD 里。按用户 2026-09-23 的决定，这些机型全部排除。

**参与训练的机型**
- 共 **105 个机型，40,526 条航班**，占 train 航班的 90.7 %。
- 按航班数分：
  - 原生机型 79.0 %，其中 OpenAP 78.7 %，C172 0.3 %；
  - own 19.1 %；
  - substitute 1.9 %。
- 阶段 C 和 D 的窗口取自同一个 train 划分。被指挥的飞机要有动力学参数，所以不会有新的机型加入。

### 3.2 机型识别：ICAO24 → 机型代码

| 数据 | 版本 | 用法 |
|---|---|---|
| FAA 注册库 | 快照 2026-09-22 | 主要来源，覆盖美国民用飞机。FAA 型号经 FAA–ICAO 对照表转成 Doc 8643 代码 |
| FAA–ICAO 对照表 | 2026-09-23 | 每一条对应都有依据：TCDS、FSB 报告或 FAA Order JO 7360.1。这张表优先于名称匹配 |
| OpenSky 飞机库 | 文件日期 2026-06-15 | 只用作交叉验证（注册历史） |
| ICAO Doc 8643 | 2026-07-10 | 校验：每一个输出的代码都必须在其中 |

- 有歧义的型号保持未解析，不猜。例如 ATR 72-212A：FAA 注册信息分不出它是 AT75 还是 AT76。
- train 划分中有 527 条航班（1.2 %）识别不出机型，这些航班被排除。

### 3.3 每个机型用到的参数

执行器是 3 自由度质点模型。每个机型只读 3 个本机量：质量 m、翼面积 S、装机推力 T_max。C_L,max 按最大起飞重量分档，阻力系数全机队相同。

| 参数 | 原生机型（OpenAP / 预设） | own | substitute |
|---|---|---|---|
| 质量 m | ACD 的 MALW | ACD 的 MALW | 被借用机型的 MALW |
| 翼面积 S、装机推力 T_max | OpenAP（预设为手调值） | TCDS、厂家文件、Poll–Schumann 参数文件；二手来源见下 | 被借用机型的值 |
| 进近速度 | ACD `Approach_Speed_knot`（MALW 下的指示空速），按 √(m / MALW) 换算 | 同左 | 被借用机型的值 |
| 着陆构型最大升力系数 C_L,max | 所有机型相同的规则：A320 系列 3.0；其他机型按最大起飞重量分档：> 100 t 为 2.4，30–100 t 为 2.7，< 30 t 为 2.2 | 同左 | 同左 |
| 阻力系数 C_D = C_D0 + k·C_L² + 失速附加阻力 | 所有机型相同：C_D0 = 0.02，k = 0.04；C_L / C_L,max 超过 0.9 后，附加阻力平滑增加，到 1 时为 0.1。OpenAP 的阻力极曲线读进了缓存，但执行器不用 | 同左 | 同左 |
| 大气 | ISA，执行器里密度随高度变化；`aero_params.stall_speed_ms`（优化器的速度下限等）用海平面密度 1.225 kg/m³；g = 9.81 m/s² | 同左 | 同左 |
| 执行器一阶滞后时间常数 | 推力 1.5 s，倾斜角 2.0 s，载荷系数 0.8 s | 同左 | 同左 |

- own 机型的资料（`docs/literature/aircraft_performance/airframe_facts.csv`，每个数都有出处、页码和存档文件的 sha256）：
  - 来源分级：1 = 型号合格证数据单（EASA / FAA，机体或发动机）；2 = 厂家文件；4 = 同行评审的数据集（Poll–Schumann
    参数文件）。Internet Archive 存档的厂家原版文件按厂家文件（等级 2）计。
  - 训练中的 54 个 own 机型：推力 44 个取自 TCDS，10 个取自 Poll–Schumann 参数文件（这 10 个的质量、翼面积、推力都取自
    该文件）；翼面积 26 个取自 TCDS，13 个取自厂家文件，10 个取自 Poll–Schumann 参数文件，5 个取自二手来源。
  - 二手来源只在两个互相独立的出处在舍入范围内一致时才用：B762、BE40、FA10、FA20、FA50 的翼面积
    （索引引用 Gunston 1980；Loftin 1985，NASA SP-468；Donald 1997，第二出处见 batch 文件）。
  - 型号合格证写明几个型号共用同一机翼或属同一型号时，翼面积从姊妹型号沿用：CRJ1、G150、GALX、LJ31、FA50。
  - HDJT 的 FAA ACD 行自相矛盾（MTOW 4,100 kg 低于它自己的 MALW 4,472 kg），所以它的 MTOW 取 EASA TCDS IM.A.352
    的 4,808 kg（只影响 C_L,max 分档）。
- ACD 进近速度的特殊情况：ACD 给出两个值（两种襟翼构型）时，取最小值和最大值。B737、B739 在 ACD 里的值有错，改用波音手册的数。每个数字都能在 `docs/reference_speeds/README.md` 查到：URL、下载日期、SHA-256 和页码。
- **以下各项是假设值，不来自公开文件**：分档的 C_L,max、阻力常数、执行器时间常数。论文里要写成假设值或标定值。
  - 执行器时间常数没有从数据辨识，因为 ADS-B 里没有滚转角。
  - A320 系列的 C_L,max = 3.0 有依据：它由 Airbus 公布的 VLS = 1.23 · Vs1g 反算得到。
- 运动方程的出处见阅读清单 §3：Weitz 2015（`weitz2015pointmass`）和 García-Heras 2013（`garciaheras2013simulator`）。

### 3.4 Suggested text

> Aircraft types were resolved from the ICAO 24-bit address with the FAA Releasable Aircraft Database (snapshot of 22
> September 2026) and checked against ICAO Doc 8643 type designators. The point-mass executor needs three
> type-specific quantities: mass, wing area and installed thrust. For the 36 types that OpenAP 2.4 [sun2020openap]
> models directly, wing area and thrust were taken from OpenAP. For each other type, they were taken from type-certificate
> data sheets, manufacturers' documents or the Poll–Schumann parameter file whenever the type's mass, wing area and thrust were all documented (54 types);
> a secondary source was used only where two independent sources agreed. Otherwise the type was flown as the nearest
> modelled airframe of the same propulsion class and approach category (22 types). Types with neither were excluded;
> none was flown as another type by default.
> Propeller aircraft were also excluded. The mass is the maximum allowable landing weight (MALW), and the approach
> speed is the speed at MALW from the FAA Aircraft Characteristics Database, scaled to the aircraft mass by √(m/MALW).
> The training split contains 218 types; 105 types (40,526 flights, 90.7 % of the split) are flown in training.

Source (EN)：
- *FAA Releasable Aircraft Database (snapshot 22 September 2026).*
- *ICAO Doc 8643, Aircraft Type Designators (online edition, last updated 10 July 2026).*
- *Federal Aviation Administration, Aircraft Characteristics Database (October 2024 release), field Approach_Speed_knot.*
- *Type-certificate data sheets (EASA, FAA) and manufacturers' documents; each source with its URL, revision and SHA-256
  in `docs/literature/aircraft_performance/airframe_facts_sources.md`.*
- OpenAP：J. Sun, J. M. Hoekstra, J. Ellerbroek, "OpenAP: An Open-Source Aircraft Performance Model for Air Transportation
  Studies and Simulations," *Aerospace* 7(8):104, 2020. DOI 10.3390/aerospace7080104。bib 键 `sun2020openap`。

### 3.5 代码与文件

| 内容 | 代码 / 文件 |
|---|---|
| 身份解析 | `simulation/aircraft/identity.py`、`simulation/aircraft/icao_type_designators.py`。身份库 `simulation/aircraft/faa_aircraft_identity.json` 由 `simulation/aircraft/build_aircraft_identity_database.py` 生成 |
| OpenAP 参数缓存 | `simulation/aircraft/openap_aircraft_parameters.json`，由 `simulation/aircraft/build_openap_aircraft_database.py` 生成 |
| ACD 进近速度和 MALW | `simulation/aircraft/reference_speeds.json`（项目用到的 193 个机型的 ACD 行）、`simulation/aircraft/reference_speeds.py` |
| 性能索引 | `simulation/aircraft/performance_index.json`、`simulation/aircraft/performance_index.py`，由 `docs/aircraft_performance/scripts/final_mapping.py`、`build_performance_index.py` 生成。分析报告：`docs/aircraft_performance/2026-09-23_missing_performance_substitution.zh.md`（§6、§9 第 6 项） |
| 机体资料（翼面积、推力、发动机数） | `docs/literature/aircraft_performance/airframe_facts.csv` 和 `airframe_facts_sources.md`（来源表、取值规则）；`airframe_facts_batch{1..4}_20261101.csv`（逐值引文、来源等级、第二来源）；`airframe_excerpts/`（原文摘录）。原件在 `data/aircraft_performance/airframes/`（不入 git） |
| C_L,max、阻力常数 | `simulation/aircraft/aero_params.py` |
| 机型 → 飞机模型 | `simulation/aircraft/aircraft_sets.py`（预设）、`simulation/aircraft/query_aircraft_parameters.py` |
| 执行器读参数 | `data_pipe/labeller/flights.py`（`flight_inputs`） |
| 运动方程 | `docs/paper_materials/executor/point_mass_3dof.md` |

---

## 4 高度基准（跨三类数据）

三类数据的高度基准不同，换算只在一个地方做一次：

| 数据 | 高度基准 |
|---|---|
| ADS-B `geoaltitude` | WGS84 椭球高（HAE） |
| CIFP 阈值 | 同一点同时给 HAE 和 MSL |
| 进近图、MVA、DOF、机场标高 | MSL |

- 换算在 `flight_scenarios` 这一层做（`data_pipe/flight_scenarios/datum.py`）：HAE → MSL，N 取自 CIFP（美国本土约 −33 m）。输出 CZML 时再换回 HAE。
- 下载流水线保持 HAE，不换算。
- 详细说明：`data_pipe/flight_scenarios/CLAUDE.md`、根目录 `CLAUDE.md` 的 "Vertical datum"。

---

## 5 引用状态

| 数据 | bib 键 | 在 bib 里？ |
|---|---|---|
| OpenSky | `schafer2014opensky` | 是 |
| ADS-B 格式 | `sun2021riddle`、`faa2019ac90114b` | 是 |
| OpenAP | `sun2020openap` | 是 |
| 质点运动方程 | `weitz2015pointmass`、`garciaheras2013simulator` | 是 |
| FAA CIFP、ARINC 424 | — | **否**，需另补 |
| FAA Aircraft Characteristics Database | `faaacd2024` | 是（2026-10-31） |
| 型号合格证数据单（TCDS）：定义、内容、发布处 | `faa2023order81104c`、`faa2015order8110121`、`easa2025part21`、`faadrs`、`easatcds` | 是（2026-10-31） |
| 飞机机体资料：Poll–Schumann 参数文件；二手来源 Gunston 1980、Loftin 1985（NASA SP-468）、Donald 1997；厂家文件 | — | **否**，需另补 |
| FAA d-TPP、NASR、DOF、注册库；ICAO Doc 8643；OurAirports；IEM；USGS | — | **否**，数据集一般写在正文或脚注，是否进 bib 由论文格式决定 |

### 6.7 Table 6.2 test flights of the five training airports (read 2026-11-12 on the workstation)

- 取什么：`trajectory_data_process/outputs/harvest/<ICAO>/arrivals/manifest.json` 的到达记录，按 `landing_time_utc − 9 h` 的日期归入运行日，再按 `traffic_scene/day_split_20260924.json`（seed 1337）的 test 天计数。只读元数据（降落时间），不打开轨迹，不标注（测试日封存）。
- 结果（test）：KMSY 965，KRDU 3,363，KSJC 2,576，KSMF 1,264，KSTL 1,725，合计 9,893。
- 同法得 train 44,939、select 6,945、val 10,797 条到达；train 标注成功 44,303（差值为标注拒绝和被排除的跑道），所以 test 列是标注前的计数，表注已说明。
- KAUS 一行仍是标注后的 28,455（`instruction_language/v24_20261101_kaus/readout.json`）；同目录 arrival manifest（harvest-heldout）有 28,879 条到达。

### 6.8 Windows lost at the first predicted step (Ch. 6, Multi-Aircraft Scenario Construction; read 2026-11-12 on the workstation)

- 文件：`4dTrajectory/outputs/POOLED/post/windows_ifr_v24_20261101/census.json`（written 2026-11-01，instructions = instruction_language/v24_20261101），键 `splits.<split>.lost_at_first_step.<airport>.without_runway`（`experiments/post_windows.py first_step_losses` → `traffic_windows.judge.loss_at_first_step`：被指挥飞机在第一个预测步、按记录状态、无生效跑道时已对一次失去间隔负责）。
- train：窗口 40,527（KMSY 4,810，KRDU 11,861，KSJC 9,101，KSMF 5,373，KSTL 9,382），其中 58 个（KRDU 37，KSJC 7，KSMF 3，KSTL 11，KMSY 0）；全部为 radar_or_vertical；with_recorded_runway 结果相同。
- select：6,199 个窗口中 12 个（KRDU 8，KSJC 4）。val 不在 census 中（D85）。
- 之前注释里的 40,530 是笔误，正文已改为 40,527。

### 6.9 Figure grpo_chain (Ch. 5, 5.3.2; read 2026-11-12 on the workstation)

- 文件：`4dTrajectory/outputs/POOLED/multi/<campaign>/campaign.json`（settings）与 `round_<n>/round.json`。连续链（每个 campaign 从上一个所取最后一轮的 checkpoint 开始），图中轮次 0–57：
  - 0–11 = D270 `multi_d270_hard800_from_d264_r47_20261103` 第 114–125 轮（kl_weight 未设，提交 2608cdc 的 `post/loss.py` 默认 KL_WEIGHT = 0.04；reversal_weight 0，无 waste/late 项）
  - 12–23 = D297 `multi_d297_kl001_from_d270_r125_20261110` 第 0–11 轮（0.01；reversal 0.019，waste 0.022，late 0.082）
  - 24–35 = D298 `multi_d298_leader_cap1_e1_from_d297_r11_20261110` 第 0–11 轮（waste 改为 leader 参考、cap 1、0.0077，epochs 1）
  - 36–45 = D300 `multi_d300_kl0001_from_d298_r11_20261111` 第 0–9 轮（0.001）
  - 46–57 = D303 `multi_d303_shortfall_replay_from_d300_r9_20261111` 第 0–11 轮（late_weight 0；新增间隔余量项 shortfall_weight 0.048、shortfall_margin 0.2，即最小间隔以上 20% 的带；replay_windows 800，每轮重飞以前失败的窗口，见提交 3c5311a 的 D301/D302）
- 每轮：KL = `pass.kl`；训练着陆率 / 失去间隔率 = `speaking.draw_outcomes` 的 landed / lost_separation 占全部 draw；验证日着陆率 = `selection_readout.<airport>.all` 五个机场合计 landed 占比（select days，即每轮读取的 9 个验证日）；spread = `speaking.<term>_deviation / <term>_sentences`（tied 组内对组均值的平均绝对偏差）。
- 水平值（验证日，每轮固定窗口）：掉头/分钟 = `turns_readout` 五机场 heading_reversals 之和 / flown_s 之和 × 60；落地间隔、记录间隔、延误 = `selection_readout.<airport>.all.all` 的 `spacing_s` / `record_spacing_s` / `delays_s` 的 mean 按 n 加权；验证失去间隔率 = outcomes 的 lost_separation 占比。第 11→12 轮之间读出代码改了落地时间（提交 3b8a855，接管飞机的落地时间从其起点算；D270 第 125 轮延误 −77.9 s，D297 第 0 轮 −24.9 s），故间隔与延误只从第 12 轮画起。time-to-loss 项在读出里没有水平值。
- Waste 与 buffer entries（图中第 45–57 轮 = D300 第 9 轮与 D303 第 0–11 轮）：`4dTrajectory/outputs/POOLED/multi/multi_d303_margin_read_20261112/summary_margins.json` 的 `<model>.all`（model = start, 0–11；two-tier2 提交 f6366c4d 的 D303 记录）。每个模型把 1,500 个验证窗口再读一遍（draw 0，着陆率与 `sel_landed` 逐轮相同），5,911 架受指挥飞机。Waste = `waste.mean`（已降落飞机的 −r_cap 均值，k 0.2、cap 1）：38.42 → 37.53 s；buffer entries = `margin.in_band − margin.below_1`（最小余量低于 1.2 但未失去间隔的飞机占比）：5.33 → 4.35 %。D303 第 12 轮（37.63 s / 4.28 %）不在链中，未画。
- 抽取后的数据：论文仓库 `scripts/05-implementation/data/grpo_chain_v24/chain.json`；作图 `scripts/05-implementation/plot_grpo_chain.py`。

### 6.10 Table kv_cache (Ch. 5, Accuracy and Speedup; read 2026-11-12 on the workstation)

- 表格原样取自代码仓库 `docs/paper_materials/prior/kv_cache.tex`（two-tier2 提交 772a077a，D304，runner `kv_cache` R94，代码 8788c889），只改了 caption 和 "Ratio" → "Speedup"；论文仓库 `chapters/05-implementation/tables/kv_cache.tex`。
- 数字：`4dTrajectory/outputs/POOLED/kv_cache/{b,d}_{cpu,gpu}_batch{1,8,24}_20261112/kv_cache.json`（`ts-kv-cache-v1`）。(a) 先验 `prior_holdout_b2_20261101/A/s1337`，validation 日每机场 50 个航班，共 250；(b) D303 第 11 轮，100 个 validation 窗口、380 架受指挥飞机。机器 i7-14700 / RTX 4060 8 GB，CPU 单线程钉核。做法与说明见同目录 `kv_cache.md`。
- 正文的逐步耗时（Ch. 5 Accuracy and Speedup，“47 ms … 801 ms over the last 64 of its 505 steps … 8 to 10 ms”；最长 505 行，最后 64 行 = 442–505 行无缓存均值 801.2 ms，有缓存 9.5 ms）：`kv_cache/d_cpu_batch24_20261112/ticks.npz`，按 `held`（已生成的行数）每 64 行分组求 `seconds` 均值；无缓存（run 1）1–64 行 46.7 ms，449–512 行 821.4 ms，线性拟合 1.69 ms/行、R² 0.993；有缓存（run 0）7.8–9.6 ms。同法 GPU 批量 24 无缓存 11.2 → 47.0 ms（R² 0.988），有缓存 9.2–10.2 ms；先验 CPU 批量 8 无缓存 9.7 → 38.0 ms，有缓存 3.4–3.6 ms。

### 6.11 Executor share of a batch, PyTorch vs C++ (Ch. 5, executor section; read 2026-11-12 on the workstation)

- `multi_speed` 的 `speed.json`，`parts.first_pass` 的 `executor_s / s`（单个批次的第一遍）：
  - PyTorch CPU 单线程：`multi/speed_mc7_r0_b86_cpu_20261010` 3.87 / 10.31 s = 37.5 %；`multi/speed_d241_r26_b87_cpu_20261025` 11.12 / 35.47 s = 31.3 %（均为 1200 s 窗口、24 架）。
  - PyTorch GPU：`multi/speed_mc7_r0_b86_cuda_20261010` 10.3 / 15.7 s（66 %，正文已有）。
  - C++：`multi/multi_d264_20261102.run/speed_cpu` 0.64 / 34.27 s = 1.9 %；`speed_gpu` 0.85 / 30.87 s = 2.8 %（300 s 窗口、64 架，代码 9d562bf9）；其中 speaker 23.2 / 19.3 s。
- 前后批次、代码、窗口不同，只比占比；直接对比（vocabulary_log A45 item 5 (a)）未做，torch 执行器在 `70b8af9e` 之后删除。
---

## 6 论文表格的数字来源（2026-11-10 起，按表追加）

每张表一节：数据产物、读的文件和字段、怎么数、读取日期。产物都在 工作站（仓库根目录）上，
路径相对仓库根目录。论文仓库里每张表的文件头注释指向这里。以后更新或新增表格的数字，都在本节追加，不改旧条目。

### 6.1 Table dataset-split（`chapters/06-experiment/dataset_tables.tex`）

- 产物：`4dTrajectory/outputs/POOLED/instruction_language/v24_20261101`（B22 基模型的数据，重新标注后），2026-11-10 读取。
- 划分对应：Train = `train`；Val = `select`（9 天）+ `val`（14 天）；Test = `test`（14 天，封存，不统计）。
- Direct labelled：`sentences_<split>.npz` 的 `signal_index` 长度。train 44,303；select 6,827 + val 10,640 = 17,467。
- Corrected：`closed_loop/summary.json` 的 `splits/<split>/intervals/4/sentences`（Δ = 4 s，闭环读出的句子数，即进入训练的航班）。
  train 40,527；select 6,199 + val 9,748 = 15,947。
  - 注意：不要用 `splits/<split>/drawn/flights`（train 40,548、select 6,201）。那是送进闭环的航班数，其中一部分没有得到句子
    （例如 22 条 "altitude and angle incompatible"）。2026-11-10 之前的表误用了它。
- 与 v19（`v19_20261014`）相比：direct labelled 与按机场计数完全相同；corrected 的 train 40,526 → 40,527，select 不变。

### 6.2 Table dataset-airports（同一文件）

- 产物同 6.1。按 `sentences_<split>.npz` 的 `signal_index` 取 `signals.json` 的 `splits/<split>/flights[i]["airport"]` 计数。
- Train：KMSY 4,861、KRDU 14,272、KSJC 10,004、KSMF 5,593、KSTL 9,573，合计 44,303。
- Val（select + val）：KMSY 670 + 1,141 = 1,811；KRDU 2,305 + 3,700 = 6,005；KSJC 1,676 + 2,413 = 4,089；
  KSMF 881 + 1,380 = 2,261；KSTL 1,295 + 2,006 = 3,301；合计 17,467。
- 2026-11-10 之前的表只数了 select 的 9 天（合计 6,827）。

### 6.3 Table aircraft-types（`chapters/06-experiment/tables/aircraft_types_table.tex`）

- 产物同 6.1：`closed_loop/train_4s.npz` 的 `signal_index`（40,527 条），取 `signals.json` train 航班的 `typecode`。
- 分类：`aircraft/performance_index.json`（sha256 `fc5b67d7…`）。`aircraft.performance_index._native` 为真的算 OpenAP
  （含手调预设）；否则按索引的 `decision`（own = TCDS and manufacturer data，substitute = Substitute airframe）。
  运行时需要 `PYTHONPATH=geokit/src:.`。
- 结果：OpenAP 29 型 32,010 条；own 54 型 7,733 条；substitute 22 型 784 条；合计 105 型 40,527 条。
  与 v19 相比只有 own 多 1 条（7,732 → 7,733）。§3.1 表 3-2 仍是 v19 的数字。
- 表注里阻力极曲线的说法依据 D273（`executor/v31_20261101` 用 `openap` 机体）和 `aircraft/openap_performance.py`：
  没有 OpenAP 模型的机型取同重量级 OpenAP 机型的中位数。

### 6.4 Table baseline-hyperparameters（`chapters/06-experiment/tables/baseline_hyperparameters.tex`）

- 不是数据，是设置：`learning/ts_transformer/baselines/config.py`（`BaselineConfig` 默认值；参数量见其文档字符串：
  PatchTST 798,348、iTransformer 795,656、MAIFormer 3,189,992；two-tier 基模型 985,005）和 `baselines/training.py`
  （Adam、StepLR）。2026-11-10 读取，分支 `two-tier2`。

### 6.5 Table dataset-airports 的机场标高 E 与候选跑道端（2026-11-10）

- 标高 E：FAA CIFP 周期 2608（`data/CIFP/CIFP_260806/FAACIFP18`）每个机场的机场记录（`SUSAP <ICAO>K?A`）第 57–61 列，
  ft MSL，按 0.3048 换算为 m 并保留一位小数：KMSY 3 ft = 0.9 m、KRDU 435 ft = 132.6 m、KSJC 62 ft = 18.9 m、
  KSMF 27 ft = 8.2 m、KSTL 617 ft = 188.1 m。论文表注引用 `faacifp`。
- 2026-11-10 之前表里的 KMSY 1.2 m（4 ft）和 KSTL 188.4 m（618 ft）是 OurAirports 的标高（§2.3，代码用的就是它）；
  与 CIFP 相差 1 ft。论文表改为 CIFP 的值，代码不变。
- 候选跑道端：有 LPV 最低标准的跑道端，来自同一 CIFP（§2.1），数字未变。
- 补充（2026-11-10，用户决定）：论文表保留 CIFP 的标高。代码将来也把机场参考点的标高改为 CIFP 的值
  （推翻 2026-11-04 TD29 中"保留 OurAirports 标高"的部分），由用户先测量"只改参考、不重训"对现有模型的影响；
  预计影响小，因为模型对机场泛化。在代码改完之前，代码里的 E 仍是 KMSY 1.22 m、KSTL 188.37 m（v24 `candidates.json`），
  与论文表差 1 ft（0.3 m）。

### 6.6 图 5.2（harvest_steps，KRDU 一小时：原始状态向量 → 航迹 → 降落分类）

- 时段：2026-08-23 21:00–22:00 UTC，KRDU。2026-11-11 在 工作站 上提取。
- (a) 原始行：OpenSky 查询缓存 `~/.cache/opensky/9fee0b1e407a55b3b7176adb9a7241c2.parquet`（覆盖 08-23 16:29–22:29 UTC），
  取该小时内、距机场 45 km 以内的行：46,654 行，111 架飞机（图中只画 ±30 km 内的）。
- (b)(c) 航迹与分类：`trajectory_data_process/outputs/harvest/KRDU/tracks/{assigned/<rwy>,unassignable,ambiguous,not_landing}/*.json`，
  该小时内至少有两个样本的航迹：98 条 = assigned 27（23R 19、23L 4、32 4）+ unassignable 1（N434PB，3 个样本，
  原因 "a plausible threshold bracket failed source-integrity checks"）+ not_landing 70。
- 跑道入口：FAA CIFP 2608 跑道记录（`data/CIFP/CIFP_260806/FAACIFP18`，`SUSAP KRDUK7GRW…`）。
- 提取结果存于论文仓库 `scripts/05-implementation/data/krdu_harvest_20260823/`（raw.npz、tracks.json），
  绘图脚本 `scripts/05-implementation/plot_harvest_steps.py`。

### 6.12 Table observed-gates (Ch. 6, Metrics, after Landing rate; moved from Data preprocessing 2026-11-14; read 2026-11-14)

- 表格取自代码仓库 `docs/paper_materials/results/observed_gates.{tex,md}`（two-tier2 提交 5559d668），只改了 caption、label（`tab:observed-gates`）和 vertical/lateral 两行的符号（与 `eq:landing-gates` 一致）；论文仓库 `chapters/06-experiment/tables/observed_gates.tex`。
- 数字：`data/harvest/<A>/approach/evaluation_report_flyable.json`（KMSY KRDU KSJC KSMF KSTL）与 `data/harvest-heldout/KAUS/approach/evaluation_report_flyable.json`，2026-11-14 重建（two-tier2 c2262148）。计数为各行 `verdict`、`lateral_result`、`vertical_result`、`speed_result`；fast/slow 由判定速度对 `bounds.speed_upper_ms`，high/low 由 `vertical_m` 的符号。
- 正文数字：96.1 %（88,544 / 92,164）；太快 3,117 / 3,558；超出 V_max 的中位数 1.24 m/s。均出自 `observed_gates.md`。
- 2026-11-14 补：正文对风的修正引用 IEM ASOS 存档，bib 键 `iemasos`（论文仓库 `related_work.bib`，urldate 取最近一次下载 2026-09-27；工作站 `data/metar/*/*.provenance.json` 的 `fetched_at_utc` 为 2026-09-06 至 2026-09-27，共 12 个文件）。§5 表中 IEM 一行的 "否" 至此已补。

### 6.13 Table ablation-row-interval（Ch. 6 Ablation, Instruction interval；2026-11-15 重算）

- 产物：`outputs/learning/POOLED/instruction_language/v24_20261101/closed_loop/{train,select}_{2,4,8}s.npz` 与同目录 `summary.json`（v24 = 训练所用的标注，同 6.1；只读，不重新标注、不重飞）。val 封存（D85），不读。
- 脚本：`docs/paper_materials/ablation/scripts/row_interval_numbers.py`（2026-11-15 重写）；结果 `docs/paper_materials/ablation/measured/row_interval_numbers.json`。在 工作站（two-tier2 00a34613）上运行。
- 改动一：标注版本 v19 → v24。旧表的数字来自 v19（`v19_20261014`），与训练数据不一致。
- 改动二：train 与 select 合并统计（句子数 46,727 / 46,726 / 46,726）；论文表不再分两部分。
- 改动三：Outside tolerance 的定义改为飞出的（修正后的）航迹上所有有参照的步（误差有限）中，|误差| 超过该步容差（"no level-off" 下取 final 的容差，否则取 level 的）的比例。旧值来自 summary 的 `outside_the_tolerance`，分母只数允许修正的步。
- 其余列（steps、instructions、corrections、end offset、landed）由数组直接重算。

### 6.14 Ch. 1 Safety paragraph, accidents by phase of flight (read 2026-11-15)

- Text: "Final approach and landing make up only about 4% of flight time, yet they account for 48% of fatal accidents of commercial jets from 2016 to 2025" (thesis repo `chapters/01-introduction.tex`, paragraph Safety).
- Source: Boeing, Statistical Summary of Commercial Jet Airplane Accidents, Worldwide Operations 1959–2025 (April 2026), PDF p.15, "Percentage of Fatal Accidents and Onboard Fatalities | 2016‑2025". bib key `boeing2026statsum`.
- 48% = final approach 13% + landing 35% of fatal accidents. 4% = exposure (flight time for an estimated 1.5-hour flight) final approach 3% + landing 1%.
- Same table, not used in the text: takeoff + initial climb 22% of fatal accidents, 2% of flight time. Onboard fatalities: final approach + landing 39%.

### 6.15 Tables baselines-landing and baselines-runway (Ch. 6, Single-aircraft control; updated 2026-11-16)

- 2026-11-15 re-read on 1,000 test flights inside the selection (200 per airport); the 2026-11-07 read (986 inside) is void. Documented in code repo `docs/paper_materials/results/baselines_comparison.{md,tex}` (two-tier2 9064fc16).
- Outputs on the workstation: `outputs/learning/POOLED/baselines/test_inside_20261115/` (code 3d7d4312, `SHA256SUMS`); numbers from R88 v5 `track_end/<model>/rows.jsonl` and rollout `summary.json`, recomputed 2026-11-16 with `/tmp/bl_scratch/table.py` — all match the md. Base 2-min ADE 634 m is the mean over 996 tracks.
- Ch. 6 text numbers taken from the same read: base 97.4 %, 246 of 974 landings on a non-observed runway (md, "跑道选择"); iTransformer + runway 91.5 % reached, 4.1 % in gate, 78 m mean above gate centre.
- Optimization row: empty until its re-read on the same 1,000 flights (.106). The footnote ‡ numbers ([num]) and the old median-0 explanation (95 unsolved, 891 flown, 453 inside the gate, 40 failing only speed) belong to the void 11-08 read.
- Ch. 6 text, cross-track explanation (2026-11-16): base `right_of_course_m` from `track_end/b22_base/rows.jsonl` (inside, 1,000): landed 974 mean |·| 6.7 m; 11 trajectories end far from the airport (ground_contact 3, dynamics_failure 8), max 24,238 m; these 11 make 82 % of the sum of |·|; overall mean 52.2 m, median 6.5 m.

### 6.16 Table multi-aircraft (Ch. 6, Multi-aircraft control; 2026-11-16)

- Test windows `outputs/learning/POOLED/multi/test_windows_v24_20261115` (rule-4 rebuild): real 1,500 windows / 6,142 commanded aircraft; augmented 1,500 / 6,719.
- MAiFormer rows: code repo `docs/paper_materials/results/windows_comparison.{tex,md}` (two-tier2 bd2a69d0, read 2026-11-15 19:17–19:33), `baselines/test_windows_v24_20261115/{maiformer_rel,maiformer_rwy}_{real,augmented}/summary.json` all/all/all; time = read wall clock / 1,500 (227, 232, 231, 244 s).
- Optimization real: optimizer read on .106 (code 95e6ec3e, recipe_traffic_windows_it1000.json), copied to the workstation `outputs/optimization/POOLED/test_windows_it1000_20261115/real`, judged by `./py -m evaluation.windows.optimizer` (two-tier2 5effd283) into `real_judged/summary.json`: landed 3,157 (51.4 %), lost_separation 344 (5.6 %), no_solution 577; time `window_wall_s` mean 19.95 s, median 2.0 s (CPU of .106). The optimizer's own separation judge (optimization/traffic/check.py) is NOT used: different scene cut, establishment and responsibility from stage D's.
- Empty: Optimization augmented (read running on .106), AeroPRIME (test read waits for the D309 round).

### 6.17 Optimization rows of Tables baselines-landing and multi-aircraft (Ch. 6; read 2026-11-16 on the workstation)

- baselines-landing, Optimization row: re-read on the same 1,000 test flights inside the selection, `outputs/learning/POOLED/baselines/optimizer_test_20261115/` (code 3d7d4312, recipe `docs/paper_materials/results/optimizer/recipe_solve_it1000.json`, written 2026-11-16 02:40 UTC). Landed 488 / 1,000 = 48.8 % from `rollout/summary.json` inside/all/all (no_solution 91, counted as not landed; landing_failed 363, replay_ended 38, ground_contact 18, crossed_other_runway 2). Distances (mean / median of |·|: gate 532 / 0, along 368 / 0, cross 284 / 3, vertical 11 / 4), ArcADE median 1,171 m and 2-min ADE mean 4,092 m over the 909 flown tracks of `track_end/rows.jsonl`, by `/tmp/bl_scratch/table.py` (2-min ADE over 908 tracks). Lost separation 33.2 % (not in the table). Supersedes the "Optimization row: empty" line of 6.15.
- Ch. 6 text, Single-aircraft control: "the optimization lands 48.8 %"; the claim of the smallest median cross-track and vertical distances now holds only against the data-driven baselines (optimization median cross-track 3 m < base 6 m, vertical 4 m = 4 m).
- multi-aircraft, Optimization augmented: the .106 read `outputs/optimization/POOLED/test_windows_it1000_20261115/augmented` judged by `./py -m evaluation.windows.optimizer` (code f68871c3, 2026-11-16 02:53–02:54 UTC) into `augmented_judged/summary.json` all/all: 1,500 windows, 6,719 aircraft, landed 3,175 (47.3 %), lost_separation 631 (9.4 %), no_solution 699; time `window_wall_s` mean 32.57 s (median 2.1 s, CPU of .106). Supersedes the "Optimization augmented" part of the "Empty" line of 6.16.
- Abstract (EN + DE, 2026-11-16): "by 49 to 96 percentage points" = single-aircraft control, Table baselines-landing: 97.4 − 48.8 = 48.6 → 49 (optimization), 97.4 − 1.5 = 95.9 → 96 (MAiFormer, best data-driven). Replaces the unsourced "40".

### 6.18 AeroPRIME rows of Table multi-aircraft, Ch. 6 text and abstract (read 2026-11-16 on the workstation)

- Model: D309 round 10, campaign `outputs/learning/POOLED/multi/multi_d309_least_gap_from_d308_r11_20261115` (checkpoint sha256 19a018c7…), procedure rules "final" (the campaign's own). Reads by `chain2.sh` in `multi/test_reads_d309_r10_20261116.run/` (worktree run-d309-test).
- Real windows `test_reads_d309_r10_20261116/real/readout.json` test/all/all: 1,500 windows, 6,142 aircraft, landed 5,938 (96.7 %), lost_separation 161 (2.6 %), not_flown 18 (go_around_in_force 3, said_rows_end 15; in the denominator). Augmented `augmented/readout.json`: 6,719 aircraft, landed 6,268 (93.3 %), lost_separation 395 (5.9 %), not_flown 18.
- Time: read wall clock / 1,500 from chain.log (same rule as MAiFormer): real 08:08:41–08:12:18 UTC = 217 s → 0.14 s; augmented 08:12:18–08:17:06 = 288 s → 0.19 s (the two single-aircraft reads ran on the CPU at the same time for ~2 min). Prior on GPU (5 speak workers), executor on 6–7 CPU workers.
- Ch. 6 text vs optimization (6.16/6.17): landed +45.3 (real, 96.68 − 51.40) and +46.0 (augmented, 93.29 − 47.25); lost sep −3.0 (5.60 − 2.62) and −3.5 (9.39 − 5.88); time 19.95 / 0.145 ≈ 138, 32.57 / 0.192 ≈ 170 ("about 140 and 170 times").
- Abstract: "45 to 96 percentage points" = 45.3 (real windows vs optimization) to 95.9 (single aircraft vs MAiFormer); "2.6 % lose separation, against 5.6 %" = real windows. Replaces the 6.17 abstract line.

### 6.19 KAUS (held-out airport) landing rate, Ch. 6 Generalization and abstract (read 2026-11-16 on the workstation)

- D309 round 10, rules final, `multi/test_reads_d309_r10_20261116/kaus_real/readout.json` test/all/all (windows `multi/test_windows_kaus_real1500_v24_20261115`): 1,500 real windows, 8,530 commanded aircraft, landed 7,916 (92.8 %), lost_separation 495 (5.8 %), not_flown 43 (in the denominator). Read 08:17:06–08:25:03 UTC.

### 6.20 Table baselines-landing, row "AeroPRIME post-trained model" (Table 6.11; read 2026-11-16 on the workstation)

- D309 round 10 (rules final), `multi/test_reads_d309_r10_20261116/single1000` (prior_free_generation, seed 1337, 200 per airport, 1 sample, CPU): the same 1,000 dataset_ids in the same order as `baselines/test_inside_20261115/b22_base` (checked).
- R88 v5 track_end readout run 2026-11-16 in worktree run-d309-test (02a84eff, clean; `track_end_readout.py` and `evaluation/` unchanged since 3d7d4312) into `multi/test_reads_d309_r10_20261116/track_end_single1000`; numbers by `/tmp/bl_scratch/table.py`: landed 99.7 % (997; landing_failed 2, ground_contact 1), reached 99.9, in gate 99.8; |·| mean / median: gate 2 / 0, along 2 / 0, cross 8 / 7, vertical 3 / 3 m; ArcADE median 513 m; 2-min ADE mean 722 m over 999 tracks.

### 6.21 Table ablation-procedure and Figure procedure-trajectories (Ch. 6 Ablation, Procedure masks; read 2026-11-16 on the workstation)

- D309 round 10, procedure rules "final" vs "full" (`--procedure-rules full`), reads of `multi/test_reads_d309_r10_20261116/chain2.sh`.
- Single aircraft: `single1000` / `single1000_full` readout.json inside, summed outcomes: landed 997 / 989 of 1,000 (KRDU 200 / 197, KSJC 200 / 200, KMSY 197 / 195, KSTL 200 / 198, KSMF 200 / 200).
- Real windows: `real` / `real_full` readout.json test/all/all, 6,142 aircraft: landed 5,938 (96.7 %) / 5,897 (96.0 %), lost_separation 161 (2.6 %) / 166 (2.7 %), not_flown 18 each.
- Figure: `scripts/06-experiment/data/procedure_d309_r10/procedure_tracks.json` by `extract.py` (same folder; legs from `labeller.procedure.airport_finals` on `instruction_language/v24_20261101_test`). Track divergence final vs full (max horizontal distance at the same row): KSJC 150 of 200 > 50 m, 37 > 1 km; KRDU 84, 14. Share of pre-final track points inside the landed runway's leg areas: KSJC 64.9 % / 65.1 %, KRDU 29.4 % / 29.4 %.

### 6.22 Ch. 6 Single-aircraft control text and abstract switched to the post-trained model D309 r10 (2026-11-16)

- From `multi/test_reads_d309_r10_20261116/track_end_single1000` (6.20): landed 99.7 %; mean |cross-track| 8 m (iTransformer and MAiFormer with runway: 48 m); ArcADE 513 m, 2-min ADE 722 m; 277 of 997 landings on a runway other than the observed one (`crossed_runway != observed_runway`), 182 of them a parallel runway (same runway number).
- Abstract "45 to 98": 98 = 99.7 − 1.5 = 98.2 (single aircraft vs MAiFormer); 45 unchanged (6.18). Against the optimization in single aircraft: 99.7 − 48.8 = 50.9. Replaces the "96" of 6.17/6.18.
- (6.21, added 2026-11-16) Augmented windows: `augmented` / `augmented_full` readout.json test/all/all, 6,719 aircraft: landed 6,268 (93.3 %) / 6,220 (92.6 %), lost_separation 395 (5.9 %) / 397 (5.9 %), not_flown 18 each. KAUS full not read (the user: KAUS 不用跑 full; chain stopped 08:33:40 UTC).

### 6.23 Optimization rows re-read after the terminal speed window fix (Tables baselines-landing and multi-aircraft, Ch. 6 text, abstract EN + DE; read 2026-11-16 on the workstation)

- Chain `outputs/optimization/POOLED/test_windows_it1000_20261116.run/chain.sh` (code 5cd858f3, 10 jobs, on the workstation), 10:43–20:15 UTC: same flights, windows and recipes as 6.17; only the terminal speed window changed. Supersedes the optimization numbers of 6.16, 6.17, 6.18 and 6.22.
- Single aircraft, `outputs/learning/POOLED/baselines/optimizer_test_20261116/`: `rollout/summary.json` inside/all/all landed 540 / 1,000 = 54.0 % (no_solution 96, landing_failed 309, replay_ended 35, ground_contact 15, crossed_other_runway 4, timeout 1); lost separation 33.1 % (not in the table). `/tmp/bl_scratch/table.py` over the 904 flown tracks of `track_end/rows.jsonl`: |·| mean / median gate 357 / 0, along 222 / 0, cross 210 / 3, vertical 12 / 3 m; ArcADE median 1,054 m; 2-min ADE mean 4,111 m over 903 tracks.
- Multi aircraft, `outputs/optimization/POOLED/test_windows_it1000_20261116/{real,augmented}_tracks/judged/summary.json` all/all/all: real 6,142 aircraft, landed 3,266 (53.2 %), lost_separation 350 (5.7 %), no_solution 570; augmented 6,719 aircraft, landed 3,263 (48.6 %), lost_separation 608 (9.0 %), no_solution 716. Time = mean `window_wall_s` of `judged/windows.jsonl`: real 20.49 s (median 1.87), augmented 30.02 s (median 2.07), CPU of the workstation.
- Ch. 6 text: single "the optimization lands 54.0 %"; multi vs AeroPRIME (6.18): landed +43.5 (96.68 − 53.17) and +44.7 (93.29 − 48.56); lost sep −3.1 (5.70 − 2.62) and −3.2 (9.05 − 5.88); time 20.49 / 0.145 ≈ 141 → "about 140", 30.02 / 0.192 ≈ 156 → "about 160".
- Abstract EN + DE "43 to 98": 43 = 43.5 (real windows vs optimization), rounded down to keep the lower bound safe; 98 unchanged (6.22). Other gaps vs optimization: 44.7 (augmented), 45.7 (single aircraft, 99.7 − 54.0). EN multi sentence "53.2 %" and "from 5.7 % to 2.6 %"; DE "gegenüber 5,7 %".

### 6.24 Approach duration in the training data (Ch. 6 Baselines, data-driven models; 2026-11-16)

- The workstation: `outputs/learning/POOLED/instruction_language/v24_20261101/signals_train.npz`: 44,703 training trajectories (`offsets`), duration = last − first `time_s` of each. Min 120 s, P10 256, P25 274, median 306, mean 387, P75 516, P90 608 s; 3.1 % ≤ 240 s. Text: "lasts only about 5 min (median 306 s)".

### 6.25 Table dataset-split transposed, Arrivals row added (Ch. 6; 2026-11-18)

- Columns Train / Val / Test / Total; rows Operating days, Arrivals, Closed-loop labeled. The Directly labeled row (6.1) is dropped.
- Arrivals: the arrival counts of 6.7 (manifest arrivals by operating day, day_split_20260924 seed 1337): train 44,939; val = select 6,945 + val 10,797 = 17,742; test 9,893; total 72,574 (= the 72,574 of the Open Items line).
- Closed-loop labeled = the Corrected numbers of 6.1 (train 40,527; val 6,199 + 9,748 = 15,947); test sealed, not labeled (---).

### 6.26 Table dataset-airports switched to arrivals (Ch. 6; read 2026-11-18 on the workstation)

- Same method as 6.7 (`data/harvest/<ICAO>/arrivals/manifest.json` records, operating day = landing_time_utc − 9 h, `data_pipe/scenes/day_split_20260924.json`), now for every split. Val = select + val.
- Train / Val / Test: KMSY 4,899 / 678+1,154 = 1,832 / 965; KRDU 14,689 / 2,372+3,778 = 6,150 / 3,363; KSJC 10,067 / 1,696+2,433 = 4,129 / 2,576; KSMF 5,657 / 892+1,411 = 2,303 / 1,264; KSTL 9,627 / 1,307+2,021 = 3,328 / 1,725. Totals 44,939 / 17,742 / 9,893 (match 6.7 and 6.25).
- KAUS: 28,879 records of `data/harvest-heldout/KAUS/arrivals/manifest.json` (was 28,455 labelled).
- Headers "Train/Val/Test arrivals"; the labelled per-airport counts of 6.2 are no longer shown.

### 6.27 Waste trend in Ch. 6 Evolution of the reward (2026-11-18)

- Text: "…, which also decreases." (no number in the text; the trend below)
- Source: thesis-writing repo `scripts/06-experiment/data/grpo_chain_v24/chain.json`, key `val_waste` (the data of Figure grpo-chain, Waste panel), rounds 45–57 on the nine validation days: 38.42, 38.25, 38.14, 38.05, 37.96, 37.95, 38.03, 38.19, 38.00, 37.96, 38.00, 37.68, 37.53 s. Not monotonic; minimum at round 57.

### 6.28 Multi-aircraft results and module ablation switched to D309 round 7 on the test windows (Table multi-aircraft, Ch. 6 text, Section Ablation study, abstract EN + DE; read 2026-11-18 on the workstation)

- Report: code repo `docs/paper_materials/results/d309_r7_test.md` (工作站, commit 105f0074). Model `multi_d309_least_gap_from_d308_r11_20261115` round 7 (checkpoint c08ed8d0…), speed mask least-gap, procedure rules final, no separation mask. Reads in `outputs/learning/POOLED/multi/test_reads_d309_r7_20261118/{real,augmented,real_traffic_off,real_joint_off}/` (real/augmented at 84cecde8, the two switched-off reads at 3117d074 with `campaign_test --switched-off`; shares recomputed at 79d9b7e5).
- New denominator (the user, 2026-11-18): the aircraft taken over. 18 aircraft-windows per set are not taken over (15 `said_rows_end`, 3 `go_around_in_force`); they fly their records.
- Recomputed independently from each `windows.jsonl` (2026-11-18, inline; outcomes starting with `not_flown` left out): real 6,124 aircraft, landed 5,936 (96.930 %), lost separation 156 (2.547 %); augmented 6,701, 6,263 (93.464 %), 385 (5.745 %); Traffic Attention off 5,271 (86.071 %), 838 (13.684 %); Joint Control off 5,919 (96.653 %), 181 (2.956 %). All match the report.
- Baselines on the same aircraft (their `windows.jsonl`, matched by window place and aircraft key, no rerun): Optimization real 3,254 (53.135 %) / 348 (5.683 %), no solution 570; augmented 3,252 (48.530 %) / 606 (9.043 %), no solution 714. MAiFormer real 192 (3.135 %) / 1,112 (18.158 %); augmented 198 (2.955 %) / 1,745 (26.041 %). MAiFormer + runway real 560 (9.144 %) / 1,126 (18.387 %); augmented 537 (8.014 %) / 1,757 (26.220 %). Baseline times unchanged (whole reads).
- AeroPRIME time: wall clock / 1,500 from `chain.log`: real 183 s → 0.122 s, augmented 228 s → 0.152 s (GPU not shared; the r10 read had other GPU work).
- Ch. 6 text: vs optimization, landed +43.8 (96.930 − 53.135) and +44.9 (93.464 − 48.530); lost sep −3.1 (5.683 − 2.547) and −3.3 (9.043 − 5.745); time 20.49 / 0.122 ≈ 168 → "about 170", 30.02 / 0.152 ≈ 197 → "about 200".
- Ablation (Table ablation-modules, one decimal since 2026-11-18 like every share in the thesis, Δ from the unrounded shares): Traffic Attention off −10.86 / +11.14 → −10.9 / +11.1; Joint Control off −0.28 / +0.41 → −0.3 / +0.4 (shown 96.7 − 96.9 = −0.2, hence "computed before rounding" in the caption). Table observed-gates also rounded to one decimal (96.07 → 96.1 etc., counts unchanged). Text: −10.9, 2.5 % → 13.7 %; −0.3, +0.4. Replaces the validation-window ablations of Tables ablation-traffic-module and ablation-joint-module (other models; `multi_modules.tex` is still used by paper.tex).
- Abstract EN + DE: 96.9 % vs 53.1 %, loss of separation 5.7 % → 2.5 %. "43 to 98" kept: 43 = 43.8 rounded down; other gaps 44.9 (augmented) and 45.7 (single aircraft, still D309 round 10 until the r7 single-aircraft read).
- Still D309 round 10 (not switched): Table baselines-landing post-trained row, KAUS 92.8 %, procedure-mask table.

### 6.29 KAUS landing rate switched to D309 round 7 (Ch. 6 Generalization, abstract EN + DE; read 2026-11-18 on the workstation)

- Report: code repo `docs/paper_materials/results/d309_r7_test.md`, section KAUS (工作站, commit 4884badb). Read `outputs/learning/POOLED/multi/test_reads_d309_r7_20261118/kaus_real/` (format ts-multi-test-v2, new denominator at read time), same 1,500 KAUS real windows as round 10 (`test_windows_kaus_real1500_v24_20261115`), rules final, code 42868fd1 (worktree run-kaus-r7), 2026-11-18 14:18:14–14:25:14 UTC (`kaus.log`).
- Recomputed independently from `windows.jsonl` (2026-11-18): 8,530 commanded aircraft, 43 not taken over (40 said_rows_end, 3 go_around_in_force), 8,487 flown; landed 7,916 = 93.272 % → "93.3 %"; lost separation 488 = 5.750 % (not in the text); old denominator 92.802 % (the former "92.8 %"). Matches the report.
- Text: "reaches a landing rate of 93.3 % on the 8,487 aircraft it takes over"; abstract EN "93.3%", DE "93,3 %". Replaces 6.19.

### 6.30 Single-aircraft post-trained row switched to D309 round 7 (Table baselines-landing, Ch. 6 Single-aircraft control, abstract check comment; read 2026-11-18 on the workstation)

- Reads: `outputs/learning/POOLED/multi/test_reads_d309_r7_20261118/single1000` (prior_free_generation --campaign, round 7, rules final, the same 1,000 test flights and order as the baselines, seed 1337, CPU; code 84cecde8, 13:54:01–13:54:34 UTC) and `track_end_single1000` (R88 track_end_readout). Report: code repo `docs/paper_materials/results/d309_r7_test.md`, section 单机.
- Recomputed 2026-11-18 inline from `track_end_single1000/rows.jsonl` (1,000 tracks): landed 998 (landing_failed 2) → 99.8 %; |·| mean / median: gate 0.0 / 0.0, along 0.0 / 0.0, cross 7.0 / 6.4, vertical 3.2 / 2.6 m → "0 / 0, 0 / 0, 7 / 6, 3 / 3"; ArcADE median 517.9 → 518 m; 2-min ADE mean 721.0 m over 999 tracks; landings on another runway than the observed one 277, of them parallel (same runway number) 183. The same computation on the round 10 rows reproduces the old row (2/0, 2/0, 8/7, 3/3, 513, 722), so the method matches table.py.
- Text: 99.8 %; mean cross-track 7 m, "about a seventh" of 48 m (48 / 7 ≈ 6.9); ArcADE 518 m, 2-min ADE 721 m; "277 of its 998 landings". Abstract "98" unchanged (99.8 − 1.5 = 98.3); check comment 99.8 %, single-aircraft gap to the optimization 99.8 − 54.0 = 45.8. Replaces 6.20/6.22.
- Still round 10: Table ablation-procedure (6.21).

### 6.31 Figure grpo_chain extended to round 116 (Ch. 6, Multi-aircraft post-training; read 2026-11-18 on the workstation)

- Chain and rules as 6.9; rounds 58–116 added: 58–93 = D303 第 12–47 轮，94–96 = D306 `multi_d306_a_without_opposite_from_d303_r47_20261114` 第 0–2 轮，97–108 = D308 `multi_d308_least_gap_from_d306_r2_20261115` 第 0–11 轮，109–116 = D309 `multi_d309_least_gap_from_d308_r11_20261115` 第 0–7 轮（KL 0.001 throughout）。Extracted inline from `round.json` (full precision); D303 r0–11 re-extracted identical to `chain.json`; every value equals the tables of `docs/paper_materials/post_training/grpo_chain_d270_d309.zh.md` §3–4. KL 0.308 → 0.714; validation landing 96.67 %, loss of separation 2.87 % at round 116.
- Waste / buffer entries, drawn every other round, rounds 62–116 only: `multi/waste_buffer_{d303,d306,d308,d309}_20261118/summary.json` `models.<r>.all` `waste_mean_s` / `buffer_entries` (runner `waste_buffer_read` 98578dd0, draw 0, 5,847 commanded aircraft): waste 37.00 → 34.22 s, buffer entries 3.44–5.30 %. The old-code read of 6.9 (rounds 45–57) stays in `chain.json` but is no longer drawn (different code, not comparable: D303 r12 37.63 s / 4.28 % old vs 36.92 s / 4.40 % new, zh.md §5.3).
- Data: thesis repo `scripts/06-experiment/data/grpo_chain_v24/chain.json` (new keys `shortfall`, `val_*_new`); plot `scripts/06-experiment/plot_grpo_chain.py`.

### 6.32 Table ablation-separation and Figure separation-trajectories (Ch. 6 Ablation, Separation mask, thesis file chapters/06-experiment/separation_mask.tex; read 2026-11-18 on the workstation)

- D309 round 7 (campaign `multi/multi_d309_least_gap_from_d308_r11_20261115`, checkpoint c08ed8d0…) on `multi/test_windows_v24_20261115`, window tracks `multi/test_tracks_d309_r7_20261118/` (`docs/paper_materials/results/d309_r7_masks.md`). Row "Off" (named "Speed" until the same day): `real/`, `augmented/` (no separation mask; speed mask least-gap and procedure rules final, the campaign's own). Row "On" (earlier "Every primitive"): `real_separation/`, `augmented_separation/` (speed mask ifr-separation, procedure rules final-intercept-missed).
- Landed and total lost separation: `readout.json` test/all/all/all `landed_share`, `lost_separation_share` (denominator `flown`). Real 6,124 flown: landed 96.93 / 96.78 %, lost 2.55 / 2.22 %. Augmented 6,701 flown: 93.46 / 91.96 %, 5.75 / 6.24 %.
- Split and go-arounds from `aircraft.jsonl` via `evaluation.windows.tracks.read_tracks`: an aircraft with `loss_kind` counts as "commanded" when its `other` is a flown aircraft of the same window, else "recorded"; "went around" = `go_arounds` > 0. Real: commanded 76 / 88, recorded 80 / 48, went around 6 / 176 (72 landed). Augmented: commanded 151 / 251, recorded 234 / 167, went around 5 / 393 (122 landed).
- Figure: `scripts/06-experiment/data/separation_d309_r7/separation_tracks.json` (thesis repo) by `extract.py` in the same folder, KRDU windows of 300 s on the real list: 100 windows, 338 aircraft; off 319 landed, 17 lost separation, 1 went around; on 318, 14, 19.

### 6.33 Table grpo-hyperparameters, KL weight corrected (Ch. 6; 2026-11-18)

- KL weight $\beta$: "0.01 (0.001)" → "0.04 (0.001)". The table was wrong; the post-training starts at 0.04 (user confirmed 2026-11-18), as in the Ch. 6 text (Model and training configuration, Tuning the KL weight) and Figure grpo_chain (0.04 → 0.01 at round 12 → 0.001 at round 36; chain of 6.9 / 6.31). Value in parentheses unchanged: 0.001 in the final rounds (6.31, "KL 0.001 throughout" for D306–D309).

### 6.34 Abstract EN + DE, lower bound of the landing-rate gain (2026-11-18)

- "43 to 98" → "44 to 98" (DE "43 bis 98" → "44 bis 98"): the lower bound 43.8 (multi-aircraft, real windows, 96.9 − 53.1; 6.28) is now rounded like the upper bound 98.3 (single aircraft, 99.8 − 1.5; 6.30), not truncated.
