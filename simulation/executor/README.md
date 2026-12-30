# executor — 执行器

两层模型的执行器：一个自动驾驶，每秒读一次飞机状态和此刻生效的词，把词翻译成想要的变化率，由点质量动力学方程精确反解出
推力、坡度、载荷因子，经作动器的一阶滞后（观测器加精确反求）发出指令，再用 ts 控制路径的动力学（带三个一阶作动器）积分一秒。
它不读程序数据，不学习，不从数据取参数；时间只来自词（三列的提前量），限制只来自物理极限和已有明确值。

**设计文档**：[`executor.md`](../../docs/learning/ts_transformer/two_tier/design/executor.md)（执行器与判定）；下表"设计文档"
一列是它的节号。执行器只飞词，没有截获、沿线跟踪、着陆瞄准与下滑道下限；高度词是机场标高 E 以上的高度，在 T + E MSL 上飞。

**代码是 C++**（2026-11-02 起，[`cpp/`](cpp/README.md)）：下表里各律、反求和 plant 的模块只保留设计说明和常量，计算在 C++
核心里；`executor.py` 与 `single.py` 是它的 Python 外壳。每个工作树要先构建一次（`cpp/README.md`"构建"）。

| 模块 | 做什么 | 设计文档 |
|---|---|---|
| `executor.py` | 批量执行器 `Executor`（C++ `Batch` 的外壳）：一个控制周期（`cycle`）、一行 Δ 连飞（`fly_row`）、整句飞完的循环（`fly`）、复制与合并；航班在判定结束它的地方结束（D79） | §5.3 |
| `lateral.py` | 横向律：航向词（听到时按生效跑道的航道换算成航迹），到达时刻 = 听到 + L；"复飞"不改航向目标 | §5.4 |
| `vertical.py` | 纵向律：角度词的坡道（到达时刻 = 听到 + L_γ）、物理停止边界的改出、已捕获、"平飞"路径角 0；复飞时的爬升角 1.885° 到规格的上限（v31 为 3°） | §5.5 |
| `speed.py` | 速度律（到达时刻 = 听到 + L_v）、"未指定"的速度（评估速度窗口的中点，按此刻的质量与载荷因子，换成真空速；复飞时保持复飞那一行的空速）、失速下限（无裕度） | §5.6 |
| `inverse.py` | 观测器与死拍反求；想要的变化率 → 坡度、载荷因子、推力指令；φ_phys、滚转率 p、停止坡度、载荷与推力范围 | §5.3–§5.6 |
| `plant.py` | 积分一个周期（控制路径的点质量动力学，带三个一阶作动器） | §5.3 |
| `frame.py` | 动力学的状态读成词的坐标（罗盘航迹、机场坐标系，原点在机场参考点，D81） | §5.2 |
| `sentence.py` | 每个周期生效的词；句子按自己的行说出（D57） | §3.2、D57 |
| `data_pipe/labeller/flights.py` | 重建航班的输入，与句子产物逐行核对 | §7.2 #4 |
| `simulation/landing_judge.py` | 三层判定：限制、每个词、结局（着陆 = 评估包的判定，D196；决断高检查只作记录，用 `candidates.json` 里每条跑道公布的 TCH、下滑角、决断高，D61；按每个周期的 R 与 G） | §5.8 |
| `learning/ts_transformer/autopilot/replay.py` | 回放：抽样、谁进门、飞、判；打开规格时的核对 | §7.1、D71、D73 |
| `params.py` | 执行器的参数与约束（p 与三个时间常数是规格 runner 里的值：p 为决定 D222，时间常数为假设值） | §8 |
| `spec.py` | 执行器规格；规格只给飞得出它参照航迹的代码打开（每次打开都核对，D73） | §7.2 #3 |
| `learning/ts_transformer/autopilot/conformance.py` | 按航迹核对：参照航迹的写出、三种方式各飞一遍、按容差比；D81 的行为核对（改动每个候选的垂直路径、移动原点） | §7.2 #3、D81 |
| `in_wind.py` | 风：执行器规格的 `words_frame` 为 `air` 时，每架航班带它机场的风场（`wind.WindField`）和它自己第 0 周期的 UTC 时间；C++ 每个周期按航班的时间与高度读风，读不到风的点按名拒绝 | 风的设计 W3（`docs/wind_air_referenced_words.md`） |
| `single.py` | 单机单条（C++ `Single` 的外壳）：一架航班（核对的 ``single`` 飞法、后端现飞） | §6 第 5 项 |
| `cpp/` | 执行器的 C++ 核心：批量接口 `Batch` 与单个接口 `Single`，同一个核心；目录、构建、接口数据见 [`cpp/README.md`](cpp/README.md) | §5.3 |
| `gen_cpp_constants.py` | 从 Python 常量生成 `cpp/include/autopilot/constants.hpp`；`--check` 检查是否过期 | — |

**改代码之前**：执行器按航迹核对，不按源码指纹（用户 2026-10-01，D73）。改了本包或它直接 import 的仓库模块的代码之后，
跑一次 `python learning/run_ts.py conformance --instructions <句子产物> --executor <规格目录>`（约 30 s）：参照航迹按三种方式
（单机批量、多机批量、单机单条）各飞一遍，全在容差内（状态 1e-6 m）就说明行为没变，规格、训练、读数都不用重跑；超出容差说明行为变了，
要按新代码写新规格（`learning/run_ts.py executor_spec`，它会连参照一起写）。没有通过记录：每个打开规格的进程在工作之前自己再跑这项核对
（D73）。只改说明文字和注释不用核对。

测试：`tests/test_autopilot.py`、`tests/test_executor_conformance.py`、`tests/test_executor_cpp.py`；后端现飞
`apps/aeroviz_backend/tests/test_single_executor.py`、`test_autopilot_segment.py` 等。
