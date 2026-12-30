# cpp — 执行器的 C++ 版

执行器的 C++ 实现。**自 2026-11-02 起它就是执行器**（用户 2026-11-02："引入进来。包括前端，也用cpp版"）：`../executor.py`
（`Executor`，批量）和 `../single.py`（`SingleExecutor`，单架，后端现飞用）只是它的 Python 外壳，把 torch/numpy 的输入交给它、
把记录读回成 `Flown`。原来的 torch 版各律与纯 Python 版 `single.py` 已删除。

两个接口用同一个核心 `Flight`（一架飞机的全部状态和它自己的记录）：`Batch` 是一组 `Flight` 共用一个时钟，`Single` 是一个
`Flight`。核心从原来的 `single.py` 逐个运算翻译过来，不依赖 torch（libtorch），只用 C++17 标准库，Python 绑定用 pybind11。
注释按教学风格写：每个文件开头有一段"C++ NOTES FOR THE READER"，解释这个文件里第一次出现的 C++ 写法。

**核对**：v31 规格的参照航迹（`executor_conformance`），四种飞法全部在容差内：batch / staggered / single 状态差 2.4e-8 m，
moved 2.3e-6 m（容差 1e-6 m，moved 的水平容差另定）；闭环读数的参照 2.1e-8 m（2026-11-02）。

## 目录

| 路径 | 内容 | 对应的 Python |
|---|---|---|
| `CMakeLists.txt` | 构建：静态核心库 `autopilot_core` + Python 模块 `_executor_cpp`（输出到 `autopilot/`） | — |
| `include/autopilot/constants.hpp` | **生成的**常量，不要手改（`../gen_cpp_constants.py`） | 各常量所在模块 |
| `include/autopilot/types.hpp` | 接口数据结构（下面"接口数据"一节） | `FlightInputs`、`AirportCharts`、`Runways`、`WordsNow`、`Kinematics`、`Flown` |
| `include/autopilot/numeric.hpp` | torch 对 NaN 的语义：`tmin`、`tmax`、`tclamp`、`tsign`、`tremainder`（CPython 的浮点 `%`）、`wrap180`、`radians`、`degrees`、`all_finite` | 原 `single.py` 开头的辅助函数 |
| `include/autopilot/frame.hpp` | `read_state`、`relative` | `frame.py`、`lateral.relative` |
| `include/autopilot/plant.hpp` | `isa_density`、`polar`、`max_thrust_share`、`thrust_range`（机体 fleet / openap）、`Plant`（RK4，三个一阶作动器） | 控制路径的 `rollout_control_endpoints`、`aircraft.openap_performance` |
| `include/autopilot/laws.hpp` | `Lateral`（含 `word_rate`）、`Vertical`（含 `stop_angle`）、`Speed`（含 `unspecified_ias_mps`） | `lateral.py`、`vertical.py`、`speed.py` 的文档 |
| `include/autopilot/inverse.hpp` | 反求（控制律读飞机的作动器，D293）：`decays`、`load_ceiling`、`bank_limit_rad`、`stop_bank_rad`、`bank`、`load`、`thrust_fraction`、`steer` | `inverse.py` 的文档 |
| `include/autopilot/ends.hpp` | 航班在哪里结束 | `ends.py` |
| `include/autopilot/flight.hpp` | `Flight`：一架飞机的一个周期、保持（halt）、记录 | 原 `single.SingleExecutor` |
| `include/autopilot/single.hpp` | 单个接口 `Single` | `single.SingleExecutor` |
| `include/autopilot/batch.hpp` | 批量接口 `Batch`、`Part` | `executor.Executor` |
| `src/*.cpp` | 与头文件一一对应的实现 | |
| `bindings/module.cpp` | pybind11 模块 `executor._executor_cpp`；类 `Plant` 单给动力学（优化器的回放飞它，`optimization/scenario_replay.ExecutorPlant`）；子模块 `detail` 把核心的各部分单独给测试用 | |

测试：
- `../../tests/test_executor_cpp.py`：与 Python 的接缝——常量头文件是生成文本、记录的标志名顺序、按名字拒绝错误形状、
  `Plant` 一个周期等于控制路径的 rollout（1e-9 m）、`max_thrust_share` 等于 Python 公式、`read_states` 给出机场坐标系里的位置（`horizontal_from_latlon`）、罗盘航迹和 V cos γ；
- `../../tests/test_autopilot.py`：设计规则，经 `detail` 调用 C++ 的各部分（死拍观测器、精确反求、各限制、停止坡度、保守的
  停止角、"未指定"是速度窗口的中点）以及整条航班的行为；
- conformance（`conformance --executor`，每个打开规格的进程都跑）：参照航迹按每种飞法飞一遍；
- `optimization/tests/test_replay_plant.py`：`Plant` 与优化器的 casadi 作动器模型在同一组指令下飞同一条航迹（0.5 s 步长 ≤ 3 cm）。

## 构建

```bash
conda activate aeroviz        # 需要 pybind11（pip）、cmake ≥ 3.19、g++ ≥ 9
cmake -S simulation/executor/cpp -B simulation/executor/cpp/build
cmake --build simulation/executor/cpp/build -j
# → simulation/executor/_executor_cpp.cpython-312-x86_64-linux-gnu.so（git 忽略）
```

- 构建前，CMake 会运行 `gen_cpp_constants --check`；头文件过期时构建失败。修复：
  `./py -m executor.gen_cpp_constants`（在仓库根目录下运行）。
- 编译选项：`-ffp-contract=off`，不用 `-ffast-math`，不用 `-march=native`。原因：FMA 和重排会改变末位，NaN 必须按 torch 的语义传下去。
  C 库的 `sin`/`sqrt`/`atan2` 与 torch 的末位本来就不同，这一点 `single.py` 已经接受；比较靠 conformance 的容差。
- 包的 setuptools 构建不知道这个项目；改了 C++ 之后要自己再构建一次。
- **每个工作树都要构建一次**（`.so` 被 git 忽略，不随检出出现），正式运行用的 run 工作树也一样；没有构建时
  `import executor.executor` 报 `ImportError`，信息里就是上面的命令。

## 接口数据

单位一律 SI（m、m/s、rad、s、kg、N）。数组按 C 顺序；dtype 不对时绑定会转换。形状只在绑定里检查一次，形状不对就报
`ValueError`，错误信息带参数名。例外：`Config.time_constants_s` 和 `WordsNow.issued_step` 是定长元组，长度不对时 pybind11
报 `TypeError`。B 是航班数，C 是候选跑道数（一个批量里补到最宽的机场，补的行是 NaN）。

### `Config` — 每个执行器一个，所有航班共用

由 Python 侧用 `ExecutorParams` 和 `Words`/`VocabularySpec` 填写。填写前要先调用 `ExecutorParams.check(spec, step_s)`，
核心不会再检查这些值。

| 字段 | 来源 | 含义 |
|---|---|---|
| `cycle_s` | `ExecutorParams.cycle_s` | 控制周期 Δt |
| `bank_rate_deg_s` | `ExecutorParams.bank_rate_deg_s` | 最大滚转率 p |
| `time_constants_s` | `ExecutorParams.time_constants_s` | (τ_推力, τ_坡度, τ_载荷) |
| `bank_error_gain` | `ExecutorParams.bank_error_gain` | 坡度上限 ≤ 增益 × 航向误差；0 = 不限（D215） |
| `heading_lead_s` / `angle_lead_s` / `speed_lead_s` | `VocabularySpec` | 三列的提前量 L、L_γ、L_v |
| `climb_angle_centre_deg` | `VocabularySpec` | 爬升词的角度 |
| `lined_up_deg` | `VocabularySpec` | 穿越时算作对正的角度（`ends`） |
| `angle_climb` / `n_descent` | `Words` | 爬升类的编号；下降类数（下降类为 1..n_descent，平飞为 `ANGLE_LEVEL` = 0） |

`time_limit_s`、`reserve_s`、`step_s` 不放在 `Config` 里：前两个按航班或按执行器给出，`step_s` 只在 Python 侧检查时用到。

### `Batch(config, *, ...)` — 每架航班一行

| 参数 | 形状 / dtype | 来源 | 含义 |
|---|---|---|---|
| `initial_state` | [B, 7] f64 | `FlightInputs.initial_state` | 起始状态 (lat°, lon°, alt m MSL, V m/s 空速, ψ rad, γ rad, m kg)；ψ 是数学方向（东为 0，逆时针为正），正坡度向左转 |
| `aero_params` | [B, 6] f64 | `FlightInputs.aero_params` | 阻力极曲线 (S m², Cl_max, Cd0, k, stall_threshold, k_stall) |
| `frame_params` | [B, 4] f64 | `FlightInputs.frame_params` | 积分图 (lat0°, lon0°, alt0 m, heading)；原点是机场参考点、高度为机场标高（D81） |
| `max_thrust_n` | [B] f64 | `FlightInputs.max_thrust_n` | 装机总推力 N |
| `bypass_ratio` | [B] f64 | `FlightInputs.bypass_ratio` | 涵道比；机体 ``fleet`` 时为 NaN（推力范围 −0.2…1.0），``openap`` 时推力上限随速度和高度下降（`max_thrust_share`）。Python 外壳先核对它与规格的机体一致 |
| `charts` | [B, 4] f64 | `AirportCharts` 的四个字段，按此顺序 | (lat0°, lon0°, 每经度米数, 机场标高 E m MSL)；词读位置用的机场坐标系 |
| `runways` | [B, C, 6] f64 | `Runways` 的六个字段，按此顺序 | 每个候选：(入口 e m, 入口 n m, 航道 °罗盘, 入口标高 m, 着陆横向限 m, 跑道横向限 m)；补齐的行全是 NaN |
| `approach_speeds` | [B, 3] f64 | `Speed.approach_speeds` | (下限 m/s, 上限 m/s, MALW kg)；机型没有公布值时为 NaN |
| `time_limit_s` | [B] f64 | `Executor` 的 `time_limit_s` | 时间限，从航班自己的第 0 周期算 |
| `start_cycle` | [B] i64 | `Executor` 的 `start_cycle` | 航班开始的批量周期；单机批量全是 0，不能为负 |
| `reserve_s` | float | `Executor` 的 `reserve_s` | 复飞最多能加的时间（每次 `GO_AROUND_EXTRA_S`） |
| `threads` | int，默认 1 | 新增 | 每个周期用几个工作线程飞各个航班；1 = 在调用线程里飞。闭环用进程池跑时取 1，避免线程数超过核数 |

方法：

| 方法 | 输入 | 输出 | 对应 |
|---|---|---|---|
| `cycle(words, sentence_s)` | `WordsBatch`，[B] f64 | — | `Executor.cycle` |
| `fly_cycles(words, count)` | `WordsBatch`，int | [B, count, 7] f64：每个周期结束时的状态 | `Loop.step` 里同一行词连飞几个周期；句子时间 = max(own_cycle, 0) × cycle_s |
| `now()` | — | dict，`Kinematics` 的字段名，每个 [B] f64 | `Executor.now` |
| `states()` | — | [B, 7] f64 | `Executor.state` |
| `own_cycle()` / `done()` / `halted()` | — | [B] i64 / bool / bool | 同名 |
| `done_cycle()` / `time_limit_s()` / `level_captured()` | — | [B] i64 / f64 / bool | 结束的自身周期（没结束：`cycles − 1 − start`）/ 此刻的时间限 / 纵向律是否已捕获高度 |
| `count` / `cycles` / `len()` | — | int | 已飞的批量周期数 / 排好的批量周期数 / B |
| `halt(flights)` | [B] bool | — | `Executor.halt` |
| `extend_time_limit(seconds)` | [B] f64 | — | `Executor.extend_time_limit` |
| `take(flights)` | [K] i64，可重复，K ≥ 1，每个在 [0, B) | 新 `Batch`，保留原批量的 `cycles` | `Executor.take` |
| `Batch.together(parts, threads=1)` | `[(batch, flights [K] i64, shift int), ...]`，每部分的下标同 `take` | 新 `Batch`，`cycles` 重新排 | `Executor.together` |
| `flown()` | — | dict，`Flown` 的字段名（见下） | `Executor.flown` |

`cycle` 和 `fly_cycles` 在核心计算期间释放 GIL。

### `WordsBatch(*, ...)` / `WordsNow(*, ...)` — 一个周期生效的词

`WordsBatch` 每个字段是 [B] 数组（`issued_step` 是 [B, 5]）；`WordsNow` 是单架航班，每个字段是标量（`issued_step` 是 5 个整数）。
字段与 `sentence.WordsNow` 一致。C++ 收到的是已经解码的值，句子查表（`Sentences.at` / `Spoken.at`）留在 Python 侧。

| 字段 | dtype | 含义 |
|---|---|---|
| `runway` | i64 | 生效跑道 R，`runways` 里的下标 |
| `go_around` | bool | 复飞状态 G |
| `heading_rel_deg` | f64 | 航向词：相对 R 航道的航迹，(−180, 180] |
| `level_m` | f64 | 高度词：机场标高 E 以上的高度 T（"不改平"时为 NaN） |
| `no_level_off` | bool | 高度词"不改平" |
| `angle_class` | i64 | 角度列的类：`ANGLE_LEVEL`、1..n_descent 或 `angle_climb` |
| `angle_deg` | f64 | 该类的名义路径角，下降为正（平飞为 0） |
| `speed_mps` | f64 | 地速目标（"未指定"时为 NaN） |
| `unspecified` | bool | 速度词"未指定" |
| `issued_step` | i64 [5] | 每列生效的词是在哪一步说出的；按 `COLUMN_RUNWAY`、`HEADING`、`ALTITUDE`、`ANGLE`、`SPEED` 排列 |

### `Single(config, *, ...)` — 一架航班

参数与 `Batch` 的一行相同，只是去掉 B 这一维：`initial_state` [7]、`aero_params` [6]、`frame_params` [4]、`max_thrust_n` float、`bypass_ratio` float、
`chart` [4]、`runways` [C, 6]、`approach_speeds` [3]、`time_limit_s` float、`reserve_s` float。没有 `start_cycle`（固定为 0），
也没有 `threads`。

方法：`cycle(words: WordsNow, sentence_s)`、`now()`（dict，每个值是 float）、`done`、`count`、`cycles`、`flown()`（一架的批量）。
调用方在 `done` 为真时停下，和 `single.fly` 一样；`stop_cycle` 和 `superseded` 留在 Python 侧。

### `flown()` 的输出 — `executor.Flown` 的字段

T 是记录下来的周期数。每架航班的行从它自己的第 0 周期开始；在批量里开始得晚的航班，最后一行重复到批量的长度。

| 键 | 形状 / dtype | 含义 |
|---|---|---|
| `states` | [B, T+1, 7] f64 | 每个周期边界的状态 |
| `commands` | [B, T, 3] f64 | 发出的指令（推力比例、坡度、载荷因子） |
| `actuators` | [B, T+1, 3] f64 | 作动器在每个周期边界实际达到的值 |
| `wanted` | [B, T, 3] f64 | 限制之前各律要的变化率（航迹率 °/s、路径角率 rad/s、速度率 m/s²） |
| `limits` | dict：`LIMITS` 的名字 → [B, T] bool | 每个周期碰到的限制 |
| `modes` | dict：`MODES` 的名字 → [B, T] bool | 各律在本周期之后的状态 |
| `runway` | [B, T] i64 | 每个周期生效的 R |
| `done_cycle` | [B] i64 | 在哪个自身周期结束时航班结束；没结束：T − 1（批量里是 `cycles − 1 − start`） |
| `sentence_s` | [B, T] f64 | 每个周期的句子时间 |
| `cycle_s` | float | 控制周期 |

Python 侧用 `torch.from_numpy` 把这些数组装成 `Flown`，判定（`judge`）不用改。

## 设计要点

- **每架航班自己记录。** `Flight` 只记录自己飞过或被保持（halt）的周期，从自己的第 0 周期开始。所以 `take` 就是复制几个
  `Flight`，`together` 只需要把各部分的开始周期按 `shift` 移动，不用像 torch 版那样重新排列记录。
- **等待中的航班**（批量周期 < `start_cycle`）不参与计算，也不记录任何东西。**被保持的航班**（`halt`）每个周期记录一行：
  状态不变，指令重复上一条，没有限制和模式，不会结束。但它这个周期的词照样交给各律，在律状态的副本上算一遍：`wanted` 记下各律
  要的变化率，律拒绝的词照样报 `ValueError`，算完丢掉副本。这和 Python 一样：Python 对每架飞机都跑各律，再把被保持航班的状态
  放回去。**已结束的航班**继续飞，和 torch 批量一样；`done_cycle` 之后的行判定不读。
- **`take` 保留原批量的排程**（`cycles`），所以没结束航班的 `done_cycle` 不变；`together` 才重新排。这与 Python 一致。
- **"没结束"怎么表示由接口决定。** `Flight::done_cycle()` 没结束时返回 −1；`Single` 读成 `cycles − 1`，`Batch` 读成
  `cycles − 1 − start`，与两个 Python 版本一致。
- **自由函数**：`max_thrust_share(bypass_ratio, tas_mps, altitude_m)`；`read_states(states [B, K, 7], charts [B, 4])` → dict，
  `Kinematics` 的字段，每个 [B, K]（闭环一行 Δ 的 2 s 行在这里读成机场坐标）。
- **拒绝的情况和 Python 一样报 `ValueError`**：没有下降类却说"不改平"、复飞时说"不改平"、机型没有进近速度却用"未指定"、
  复飞把时间限延长到超过 reserve（先查所有航班，有一架不行就一架都不延长）、`together` 各部分时钟对不上、开始周期为负、
  `take`/`together` 的航班下标为空或越界。一处不同：Python 对还在等待的航班也跑各律，所以等待中的航班说了律拒绝的词也会报错；
  C++ 里等待中的航班不参与计算，不读它的词，也就不报错。绑定另外拒绝 `threads < 1` 和 `fly_cycles` 的 `count < 0`。
- **与 torch 版的两处不同**（现有调用方都不会碰到）：`flown()` 被调用时还没开始的航班没有自己的行，C++ 给它起始状态和全 0
  指令（torch 版给的是它等待时算出的行）；在开始之前就被 halt 的航班，C++ 的指令是 (0, 0, 0)。
- **`sentence_s` 只记录**：各律用的时钟是航班自己的 count × cycle_s。现有调用方给的两者相等。
