# D309 第 7 轮的测试读数和模块消融（论文用）

状态：2026-11-18 读完。论文已在 2026-11-18 换成第 7 轮（多机、消融、单机、KAUS；论文仓库的 `data_source.md` 6.28–6.30），
分母是被接管的飞机。只有 procedure masks 的消融表还是第 10 轮（`data_source.md` 6.21），要换需要第 7 轮的 `final`/`full` 读数。
论文里的比例都保留一位小数，从计数直接舍入（不从这里的两位小数再舍入）。

## 读的是什么

- 模型：`outputs/learning/POOLED/multi/multi_d309_least_gap_from_d308_r11_20261115` 第 7 轮（checkpoint sha256
  `c08ed8d0…`）。掩码用战役自己的：速度掩码 `least-gap`，程序规则 `final`，**没有间隔掩码**。
- 窗口：`outputs/learning/POOLED/multi/test_windows_v24_20261115`，test 划分。real 1,500 个窗口、6,142 架受控飞机；
  augmented 1,500 个窗口、6,719 架。与第 10 轮、MAIFormer、Optimization 读的是同一套窗口。
- 读法：`campaign_test`，每个窗口飞一次（readout 的第 0 次采样），每个模型、列表、规则和开关在测试账本里只读一次。
- 消融：同一模型、同一套权重，读数时把一种模块的输出层置零（`campaign_test --switched-off`），另一种不动：
  - 交通模块关：模型看不到其他飞机（Traffic Attention 输出为零），联合模块照常；
  - 联合模块关：受控飞机之间不读彼此要说的话（Joint Control Attention 输出为零），交通模块照常。

## 结果

**分母是被接管飞行的飞机**（用户 2026-11-18 定的新口径：没接管的飞机不是失败，不算进比例）。每个读数都有 18 架没接管，
见下文。

| 读数 | 飞行的飞机 | 降落 | 失去间隔 | 其他失败 | 时间 (s / 窗口) |
|---|---|---|---|---|---|
| real | 6,124 | **96.93 %**（5,936） | **2.55 %**（156） | 0.52 %（32） | 0.122 |
| augmented | 6,701 | **93.46 %**（6,263） | **5.75 %**（385） | 0.79 %（53） | 0.152 |
| real，交通模块关 | 6,124 | 86.07 %（5,271） | 13.68 %（838） | 0.24 %（15） | 0.127 |
| real，联合模块关 | 6,124 | 96.65 %（5,919） | 2.96 %（181） | 0.39 %（24） | 0.121 |

其他失败按读数（着陆失败 / 动力学失败 / 超时 / 触地）：
- real：20 / 10 / 2 / 0
- augmented：33 / 14 / 4 / 2
- 交通模块关：11 / 4 / 0 / 0
- 联合模块关：14 / 6 / 4 / 0

**消融相对完整模型**（real）：

| | 降落 | 失去间隔 |
|---|---|---|
| 交通模块关 | −10.86 点 | +11.14 点 |
| 联合模块关 | −0.28 点 | +0.41 点 |

差值用未舍入的比例算（838/6124 − 156/6124 = 11.137 点）；用上表已舍入的 13.68 − 2.55 会得到 11.13（2026-11-18 更正）。

**旧口径**（分母是所有受控飞机，与论文现在的第 10 轮数字和 `data_source.md` 一致）：

| 读数 | 降落 | 失去间隔 |
|---|---|---|
| real | 96.65 % | 2.54 % |
| augmented | 93.21 % | 5.73 % |
| 交通模块关 | 85.82 % | 13.64 % |
| 联合模块关 | 96.37 % | 2.95 % |

## 其他方法在同一组飞机上（同一分母）

MAIFormer 和 Optimization 读窗口时不需要接管，每架受控飞机都飞（6,142 / 6,719）。下表从它们已有的 `windows.jsonl` 里去掉两层
模型没接管的 18 架次（按窗口位置和飞机键对上，每个读数正好 18 架次），分母和两层模型一样。没有重跑。

| 方法 | real 降落 | real 失去间隔 | augmented 降落 | augmented 失去间隔 |
|---|---|---|---|---|
| 两层模型（D309 r7） | **96.93** | **2.55** | **93.46** | **5.75** |
| Optimization†‡ | 53.14（3,254） | 5.68（348） | 48.53（3,252） | 9.04（606） |
| MAIFormer | 3.14（192） | 18.16（1,112） | 2.95（198） | 26.04（1,745） |
| MAIFormer + 跑道† | 9.14（560） | 18.39（1,126） | 8.01（537） | 26.22（1,757） |

单位 %，括号里是架数。分母 real 6,124、augmented 6,701。†、‡ 同 `windows_comparison.md`，但 ‡ 的没解出架数按同一分母是
real 570、augmented 714（全部受控飞机时是 570、716；去掉的 18 架次里 augmented 有 2 架次没解出）。

和全部受控飞机做分母的数（`windows_comparison.md`）比，变化都在 0.1 个百分点以内：
- Optimization：real 53.17 / 5.70，augmented 48.56 / 9.05；
- MAIFormer：real 3.22 / 18.15，augmented 3.04 / 26.00；
- MAIFormer + 跑道：real 9.22 / 18.38，augmented 8.08 / 26.19。

两层模型对 Optimization（同一分母）：降落 real +43.79 点、augmented +44.93 点；失去间隔 real −3.13 点、augmented −3.29 点。

来源：
- MAIFormer：`outputs/learning/POOLED/baselines/test_windows_v24_20261115/{maiformer_rel,maiformer_rwy}_{real,augmented}/windows.jsonl`。
- Optimization：`outputs/optimization/POOLED/test_windows_it1000_20261116/{real,augmented}_tracks/judged/windows.jsonl`。
- 每架飞机的结局取 `outcome` 字段。
- 去掉之前的合计与各自 `summary.json` 的 `all/all/all` 完全一致（已核对）。
- 2026-11-18 用一条内联命令算，没有写脚本。

## 单机（1,000 架 test 飞机）

和第 10 轮的单机读数（`data_source.md` 6.20、6.22）同一读法：
- 读法：`prior_free_generation --campaign`，第 7 轮，规则 `final`；
- 飞机：与基线读的 1,000 架 test 飞机相同（seed 1337，每个机场 200 架），同样顺序；
- 每架采样 1 次，在 CPU 上跑；之后跑终点指标（R88 `track_end_readout`）。

单机没有接管问题，分母是全部 1,000 架。

| | 第 7 轮 | 第 10 轮（论文现在的数） |
|---|---|---|
| 降落 | **99.8 %**（998） | 99.7 %（997） |
| 没降落 | 着陆失败 2 | 着陆失败 2、触地 1 |
| 各机场降落（KMSY / KRDU / KSJC / KSMF / KSTL） | 199 / 200 / 200 / 200 / 199 | 197 / 200 / 200 / 200 / 200 |
| 平均 \|偏离航道\|（全部 1,000 条） | 7.0 m | 7.9 m（论文写 8 m） |
| 到门距离 / 沿航道 / 偏离航道 / 垂直，\|·\| 平均 / 中位数（m） | 0.0/0.0、0.0/0.0、7.0/6.4、3.2/2.6 | 2.1/0.0、1.7/0.0、7.9/6.6、3.1/2.5 |
| ArcADE（中位数） | 518 m | 513 m |
| 2 分钟 ADE（平均，999 条） | 721 m | 722 m |
| 落在另一条跑道（其中平行跑道） | 277（183） | 277（182） |

摘要里的数按第 7 轮算：
- 对 MAIFormer：99.8 − 1.5 = 98.3，仍写 98；
- 对 Optimization（单机 54.0 %，2026-11-16 终端速度窗口修正后的重读，`data_source.md` 6.23）：99.8 − 54.0 = 45.8。
  （原来写的 48.8 % 和 51.0 是被取代的 11-15 读数，2026-11-18 更正。）

来源：
- 读数：`test_reads_d309_r7_20261118/single1000/readout.json`，`inside` 各机场、各种进近的 `outcomes` 相加。
- 终点指标：`track_end_single1000/summary.json` 的 `all/all/all`；
  - 偏离航道：`rows.jsonl` 的 `right_of_course_m` 取绝对值的平均；
  - 另一条跑道：`crossed_runway` 不等于 `observed_runway`，跑道号相同的算平行跑道。
  - 到门的四个量：`rows.jsonl` 的 `gate_distance_m`、`before_threshold_m`、`right_of_course_m`、`above_gate_centre_m`
    取绝对值，对全部 1,000 条取平均和中位数（2026-11-18 补；同样算法在第 10 轮上复现论文旧的 2/0、2/0、8/7、3/3）。
- 运行：`single.sh`，代码 `84cecde8`（run worktree `run-d324`），2026-11-18 13:54:01–13:54:34 UTC。
- 测试账本：第 10 轮的单机读数在同一账本里，第 7 轮是另一个模型（checkpoint 不同），可以读一次。

## KAUS（没参加训练的机场）

和第 10 轮的 KAUS 读数（`data_source.md` 6.19）同一读法：`kaus_test.sh`，同一套 1,500 个 KAUS real 窗口
（`test_windows_kaus_real1500_v24_20261115`），规则 `final`。8,530 架受控飞机中 43 架没接管（窗口集合决定，两轮相同），
分母是飞行的 8,487 架。

| | 第 7 轮 | 第 10 轮 |
|---|---|---|
| 降落 | **93.27 %**（7,916） | 93.27 %（7,916） |
| 失去间隔 | **5.75 %**（488） | 5.83 %（495） |
| 其他失败（着陆失败 / 动力学失败 / 超时 / 触地） | 29 / 35 / 17 / 2 | 21 / 32 / 16 / 7 |
| 旧口径降落（分母 8,530） | 92.80 % | 92.80 % |

第 10 轮这一列是从它的 `windows.jsonl` 按新口径算的，它的 `readout.json` 没改（旧口径，论文现在写 92.8 %）。

来源：`test_reads_d309_r7_20261118/kaus_real/`（格式 `ts-multi-test-v2`，读时就是新口径）；代码 two-tier2 `42868fd1`，
run worktree `run-kaus-r7`；2026-11-18 14:18:14–14:25:14 UTC（`kaus.log`），读时 D324 在第 1 轮后暂停。

## 正文要交代

- **没接管的 18 架**：6 架飞机，各在同一时刻的 5、10、20 min 三个窗口里出现一次。
  - 15 架次是 `said_rows_end`：它的闭环标注句子在窗口开始前就结束了，没有能接着说的位置。在 KSJC、KSMF 各 2 架，KSTL 1 架。
  - 3 架次是 `go_around_in_force`：窗口开始时它按标注正处在复飞中，不接管。这是 KRDU 1 架。
  - 它们按记录的航迹飞，当作交通；数目只由窗口集合决定，与模型无关。
- **与其他方法比时用同一分母**：`windows_comparison.md` 里 MAIFormer 和 Optimization 的分母是全部受控飞机。同一分母
  （去掉这 18 架次）的数见上一节，表注说一句"三种方法都只算两层模型接管的飞机"。
- **两种消融的不同**：这里两种都是读数时关掉，同一个模型。
  - `ablation/multi_modules.md` (b) 的联合模块消融是训练时的（两次训练），数值不能直接对。
  - (a) 的交通模块消融是在 select 窗口上读别的模型（D234 第 27 轮），也不能直接对。
- **只读一次，没有区间**：每个数都是一次读数。
- **时间**：一次读数从开始到结束的墙钟时间除以 1,500，口径同 `windows_comparison.md` 的两层模型和 MAIFormer。
  - 读数时独占 GPU（RTX 4060），因为 D324 暂停了。
  - 第 10 轮的 real 是 0.145 s，那时 GPU 上有别的任务，所以两次的时间不能比。

## 来源与核对

- 目录：`outputs/learning/POOLED/multi/test_reads_d309_r7_20261118/{real,augmented,real_traffic_off,real_joint_off,single1000,track_end_single1000}/`。
  - 每个目录有 `config.json`、`readout.json`、`windows.jsonl` 和 `SHA256SUMS`。
  - 运行脚本和日志在上一级（`chain.sh`、`ablate.sh`、`single.sh`、`kaus.sh` 和它们的日志）。
  - 全部只读。
- 数字：`readout.json` 的 `test/all/all/all`。
  - 读完后按新口径从 `windows.jsonl` 重算过，格式 `ts-multi-test-v2`，`recomputed` 字段说明了这一点。
  - 旧口径的比例按 `outcomes` 除以 `aircraft` 算出。
- 代码：
  - real 和 augmented 在 `84cecde8`（run worktree `run-d324`）读；
  - 两个消融在 `3117d074`（`run-ablate-r7`，加了 `--switched-off`）读；
  - 新口径是 `79d9b7e5`。
- 时间（UTC，2026-11-18，`chain.log` / `ablate.log`）：
  - real 13:19:24–13:22:27（183 s）；
  - augmented 13:26:59–13:30:47（228 s）；
  - 交通模块关 13:30:49–13:34:00（191 s）；
  - 联合模块关 13:34:00–13:37:01（181 s）。
- 相关：同一模型在 select 窗口上加和不加间隔掩码的消融，见 `ablation/separation_mask.md`。
