# cpp — 掩码的 C++ 版

说话者的全部掩码（语法、程序掩码、间隔掩码与速度掩码，以及它们的组合）的计算。**自 2026-11-02 起由它计算**（用户 2026-11-02："先把mask cpp写完；注意，模块分界要清晰，
不要把cpp和python搞得不清不楚 cpp部分注释依然要教学风格"）。原因：阶段 D 一批 300 s 的 CPU 剖析里，语法掩码约 9 s、
程序掩码约 1.8 s，网络前向只有约 7 s。

## 类别：掩码按功能分，大掩码由原语组成

用户 2026-11-16："掩码如果需要有大分类 按功能分 … 大的掩码 可以用小的掩码'原语'组成 不要写得乱七八糟"。所有掩码的判定都在
C++ 里；Python 只留数据、状态，以及和评估判定器共用的规则表（`traffic_scene`）。

| 类别 | 管什么 | C++（`include/masks/<类别>/`、`src/<类别>/`） | Python 外壳 |
|---|---|---|---|
| 基础 `base/` | 数据类型 | `views.hpp`（`Matrix`、`BoolMatrix`、`view`）、`vocabulary.hpp`（词的常量、`Vocabulary`、`column_width`、`column_word`） | `grammar.vocabulary`；常量与 `words.py` 在导入时核对 |
| 原语 `primitives/` | 各掩码共用的计算，本身不是规则 | `numeric.hpp`（NaN、π、`DEG`，numpy 的 `sign`/`minimum`/`maximum`/`%`、`wrap180`）；`course`（一条进近的字段 `FinalField`、坐标系 `course_frame`、锥宽 `cone_half_width_m`、航向方向 `relative_direction`、区域 `on_final`、`ocs_m`/`floor_m`、直飞 T 秒是否仍在区域内 `stays_inside`、航迹与航道的交点 `meets_course`、切入角 `steep_interception`）；`motion`（按速率变速 `ramp_distance`/`ramp_speed`/`ramp_time`、最小间距 `least_gap`） | — |
| 语法 `grammar/` | 句子规则 1–6（`check_row`）、D62 的列掩码（`column_mask`）、跑道词之后生效的跑道与 G（`runway_after`）、自由生成里最多两次复飞（`go_around_bound`） | `grammar` | `vocabulary.grammar`（语言本身，标注器也用；报错 `Ungrammatical`） |
| 程序掩码 `procedure/` | 规则 1–12：区域与 OCS 下限（1–3）、LPV 锥（4）、FAF 之前的腿（5、6，`legs`）、复飞（7、8）、切入角（9）、DA 点之后不复飞（10）、复飞后的入口高度下限（11）、到下限强制改平（12）、复飞目标不低于公布的复飞高度（13；12 和 13 是仅有的会拦"不变"的规则）；状态更新 `take_on`；允许的词 `permitted` | `procedure`、`legs` | `vocabulary.masks.procedure`（从 CIFP 建进近与腿的数、保存状态、`ProcedureRules`） |
| 间隔掩码 `separation/` | 间隔掩码（D310/D311：`Scene`、`RowJudge`，分层、四列掩码、截止点内强制复飞 `go_around_due`）；速度掩码（crossing、least-gap，`speed_word_mask`）是速度列上的间隔掩码 | `separation`、`speed` | `vocabulary.masks.separation`（规则表 `pair_rule`、每个词的目标）、`vocabulary.masks.speed`（找前机 `next_ahead`、所需距离；都是判定器的定义） |
| 组合 `compose/` | 一行的各掩码合在一起：跑道列（`runway_allowed`）、跑道词之后各列的掩码（`later_masks`：程序掩码 ∧ 调用方）、每列允许的词（`column_allowed`：语法的补全 ∧ 本列掩码）；调用方的约束（`caller_masks`：速度掩码、指定跑道、静默行）。跑道列就是"每个跑道词下，`later_masks` + `column_allowed`(航向列) 有词可说" | `compose` | `prior/speaker.py`（`_runway_allowed`、`_later_masks`、`_allowed`）、`campaign/window_loop.py`（`caller_masks`） |

一行的顺序：先 `runway_allowed` 抽跑道词；抽到后 `later_masks` 算一次；之后每列 `column_allowed`。间隔掩码由说话循环在这
些步骤之间问（`separation_column`、`separation_runway`），只会再去掉词。哪些行用哪些掩码（静默行、D311"该复飞而不允许时这
一行不加掩码"）是循环的决定，留在 `campaign/` 里。

C++ 除了 `Scene` 和 `RowJudge` 不保存任何状态，每次调用都是"给数组，还数组"；`RowJudge` 只留一行的路径，Python 每行建一个、
行结束就丢。`Final.inside`、`Final.ocs_m`（W OCS，FAA Order 8260.58D 公式 3-4-6）、`entry_low_m`、
`established.established_at` 仍是 Python 里的定义，测试拿 C++ 的数和它们比（`region`、`established_at`）。

## 目录

| 路径 | 内容 |
|---|---|
| `CMakeLists.txt` | 构建：静态核心库 `masks_core`（源文件按类别列出）+ Python 模块 `_masks_cpp`（输出到 `simulation/vocabulary/`） |
| `include/masks/<类别>/*.hpp`、`src/<类别>/*.cpp` | 见上表；头文件说明每个函数，源文件开头的 "C++ NOTES FOR THE READER" 解释第一次出现的 C++ 写法 |
| `bindings/module.cpp` | pybind11 模块，按类别分节：常量、`Vocabulary`、语法（`column_words`、`check_row`、`column_mask`、`runway_after`、`go_around_bound`）、程序掩码（`region`、`legs_region`、`take_on`、`procedure_permitted`）、组合（`runway_allowed`、`later_masks`、`column_allowed`、`caller_masks`）、间隔掩码（`established_at`、`PredictedPartners`、`Scene`、`RowJudge`、`separation_column`、`separation_runway`、`GO_AROUND_*`）、速度掩码（`speed_word_mask`、`ramp_distance`、`ramp_time`、`least_gap`、`SPEED_*`）；开头是 "PYBIND11 IN BRIEF" |

## 接口数据

数组按 C 顺序；dtype 不对时绑定会转换（float64、int64、bool）。形状只在绑定里检查一次，不对就报 `ValueError`，信息带
参数名；跑道超出候选数报 `IndexError`。B 是飞机数，K 是批量里最多的候选数（少的机场补 NaN）。

| 参数 | 形状 / dtype | 来源 | 含义 |
|---|---|---|---|
| `vocabulary` | `Vocabulary` | `grammar.vocabulary(words)` | 每个高度词的高度（E 之上，m；"不改平"为 NaN）与半带宽，每个航向类相对生效跑道航道的角度（度），各列类数 |
| `in_force` | 五个 [B] 数组的元组 | `grammar.in_force_arrays` | (first bool, runway i64, go_around bool, altitude i64, angle i64)：本步之前生效的词；first 为真时其余不读 |
| `said` | [B, column] i64 | 调用者 | 本行较早各列已说的词 |
| `height_m` | [B] f64 | `Position.height_m` | E 之上的高度 |
| `candidates` | [B] i64 | 机场的候选跑道数 | |
| `permitted` / `caller` | 五项列表，每项 None 或 [B, 该列词数] bool | 调用者 | 每列允许的词（None：全部允许）；`column_mask` 只读后面的列 |
| `procedure` | (finals [B, K, 13] f64, joined [B, K] bool, dipped [B, K] bool, cleared [B] bool, entry_low [B, K] f64, legs [B, K, L, 15] f64, next [B, K, L] u64, on_legs [B, K] u64, reapproach [B] bool, passed [B, K] bool) | `ProcedureMasks.arrays()` | 进近的数（字段顺序 `FINAL_FIELDS`）、腿的数（`LEG_FIELDS`；L 为批量里最多的腿数，≤ 64，少的补 NaN）、每条腿的下一条腿（第 j 位为腿 j）与状态（`on_legs`：可能在的腿，第 j 位为腿 j） |
| `e_m`、`n_m` | [B] f64 | `Position` | 机场坐标系里的位置 |
| `ground_speed_mps` | [B] f64 | `Position.ground_speed_mps` | 地速（规则 4 的直线距离 = 地速 × T） |
| `lateral_horizon_s` | float 或 None | `ProcedureRules.lateral_horizon_s` | 规则 4、5 的 T = Δ + 航向提前量；None：规则 4 关闭，不挡任何航向词 |
| `branches` | bool | `ProcedureRules.branches` | 规则 5、6（FAF 之前的腿）打开；只在 `lateral_horizon_s` 不为 None 时可为真 |
| `go_around_rules` | dict 或 None | `ProcedureRules.go_around_values()` | 规则 7、8（`GoAroundRules`）：`horizon_s`（规则 8 角度检查的 T）、`gate_beyond_faf_m`、`gate_min_m`、`outside_gate_m`、`max_intercept_deg`（数值定义在 `traffic_scene.final`）；None：关闭 |
| `intercept_rules` | dict 或 None | `ProcedureRules.intercept_values()` | 规则 9（`InterceptRules`）：`horizon_s`（T）、`max_intercept_deg`（定义在 `traffic_scene.final`）；None：关闭 |

## 浮点

编译选项 `-ffp-contract=off`，不用 `-ffast-math`、不用 `-march=native`：掩码是数的比较，运算顺序与 numpy 一致（同样的
乘、加，各自舍入），比较才落在同一边。NaN 的语义同 numpy：任何比较都为假（"没有高度"就靠这一点）。

**核对**（2026-11-02，一次性，不保留）：随机输入上与被替换的 Python 完全相同——`check_row` 20 万行、`column_mask`
3000 批、程序掩码 300 架 × 40 行的 160 个掩码与 `take_on`、跑道列 40 行。

## 构建

```bash
conda activate aeroviz        # 需要 pybind11（pip）、cmake ≥ 3.19、g++ ≥ 9
cmake -S simulation/vocabulary/cpp -B simulation/vocabulary/cpp/build
cmake --build simulation/vocabulary/cpp/build -j
# → simulation/vocabulary/_masks_cpp.cpython-312-x86_64-linux-gnu.so（git 忽略）
```

- **每个工作树都要构建一次**（`.so` 被 git 忽略），正式运行用的 run 工作树也一样；没有构建时
  `import vocabulary.grammar` 报 `ImportError`，信息里就是上面的命令。执行器的模块（`simulation/executor/cpp/`）另外构建。
- 包的 setuptools 构建不知道这个项目；改了 C++ 之后要自己再构建一次。

测试：
- `learning/ts_transformer/tests/test_masks_cpp.py`：接缝——常量与名字、按名字拒绝错误形状、跑道超出候选数；
- `learning/ts_transformer/tests/test_instruction_labeller.py`：语法规则与列掩码（每个补全都经 `apply`）；
- `learning/ts_transformer/tests/test_prior_speaker.py`：程序掩码的规则、进近的数等于 `Final` 的定义（`region`）、批量与单架相同、说话者。
