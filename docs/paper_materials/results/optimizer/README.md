# 优化器测试读数（IPOPT 上限 1000 次迭代，2026-11-16 重读）

本目录的四个 recipe 是优化器测试读数的设置；本文列出用 `*_it1000.json` 做的最终读数和它们的来源。
数据不入 git（`outputs/` 被忽略），只在本机和 工作站（工作站）上。路径都相对仓库根目录。

## 来源

- **在哪里算的**：工作站（工作站，i5-12400，无 GPU），代码 two-tier2 `5cd858f3`（干净），
  `aeroviz` 环境，10 个进程，`OMP_NUM_THREADS=1`。
- **为什么重读**：两层模型 two-tier2 `7ae85e59` 改了终端速度窗口（速度在速度门的窗口内、离两边各留窗口宽度的
  10 %）；用户 2026-11-16 准许重读（"我允许这次重读"）。航班、窗口、recipe 与 11-15/16 的 it1000 读数相同；
  旧读数的只读一次记账改名留着（`*.redone-20261116T103847Z`）。
- **运行脚本和日志**：`outputs/optimization/POOLED/test_windows_it1000_20261116.run/{chain.sh,chain.log}`。
  2026-11-16 10:43Z 开始，11:04Z 单机完，15:06Z 多机 real 完，20:15Z 全部完（CHAIN DONE）。
- **只读一次的记账**（`outputs/learning/POOLED/instruction_language/v24_20261101.test_reads/`）：
  `optimizer_evaluate_0f8c65bd….json`（单机），`optimizer_windows_{real,augmented}_edeea461….json`（多机）。
- 2026-11-16 从 工作站 拷到本机（rsync，不覆盖已有文件），逐文件校验和与 工作站 一致。

## 单机（每个航班一次约束最短时间解，执行器上开环回放）

- recipe：`recipe_solve_it1000.json`（Hermite–Simpson，每段 3 个控制段，IPOPT 最多 1000 次迭代，时间上限 2000 s）。
- 航班：测试集 1,000 个（5 个机场各 200），与 `outputs/learning/POOLED/baselines/test_inside_20261115/b22_base` 相同。
- 数据：`outputs/learning/POOLED/baselines/optimizer_test_20261116/rollout/`（结局、间隔）和
  `…/track_end/`（到门的量、ADE/FDE）。

| 量 | 值 |
|---|---|
| 降落（1,000 个航班） | 540，54.0 %（直入 579 个 77.2 %，引导 421 个 22.1 %） |
| 没解出（no_solution） | 96 |
| 失去间隔（1,000 个航班；没飞的算保持） | 33.1 % |
| 失去间隔（飞了的 904 个） | 331，36.6 % |
| 有轨迹的 904 个中降落 | 59.7 % |
| arc ADE / FDE 中位数（904 条轨迹） | 1,054 m / 197 m |
| 评判器与 evaluation 判定不一致 | 0 / 904 |
| 每个航班 CPU 平均（全部 / 解出的） | 12.1 s / 8.5 s |

## 多机（固定测试窗口，联合求解）

- recipe：`recipe_traffic_windows_it1000.json`（sha256 `edeea461…`）。
- 窗口：`outputs/learning/POOLED/multi/test_windows_v24_20261115/{real,augmented}.json`（各 1,500 个窗口；
  5 个机场 × 300/600/1200 s 三种长度，每组 100 个；augmented 每组再分 A、B、D、compressed、
  compressed_further 各 20 个）。
- 数据：`outputs/optimization/POOLED/test_windows_it1000_20261116/`
  - `{real,augmented}/run/`：优化器的读数（`readout.json`、`summary.json`、每个窗口的解）；
  - `{real,augmented}_tracks/`：在执行器上回放的窗口轨迹（`evaluation.windows.optimizer`）；
  - `{real,augmented}_tracks/judged/`：窗口统一评判（`evaluation.windows.judged`），`summary.json` 是表里的数。

占比按飞机算；`summary.json` 里跨度 "all" 是三种长度的合计，不要再与各长度相加。

| 窗口集 | 跨度 | 窗口 | 飞机 | 降落 | 失去间隔 | 没解出（飞机） | 全部降落的窗口 |
|---|---|---|---|---|---|---|---|
| real | 300 s | 500 | 1,472 | 55.4 % | 6.1 % | 134 | 133 |
| real | 600 s | 500 | 1,924 | 53.2 % | 6.1 % | 178 | 89 |
| real | 1200 s | 500 | 2,746 | 51.9 % | 5.2 % | 258 | 48 |
| **real** | **全部** | **1,500** | **6,142** | **53.2 %** | **5.7 %** | **570** | **270** |
| augmented | 300 s | 500 | 1,598 | 49.9 % | 9.3 % | 161 | 100 |
| augmented | 600 s | 500 | 2,086 | 47.3 % | 10.0 % | 232 | 70 |
| augmented | 1200 s | 500 | 3,035 | 48.8 % | 8.3 % | 323 | 40 |
| **augmented** | **全部** | **1,500** | **6,719** | **48.6 %** | **9.0 %** | **716** | **210** |

augmented 按增广种类（三种跨度合计，各 300 个窗口）：

| 种类 | 飞机 | 降落 | 失去间隔 | 没解出 |
|---|---|---|---|---|
| A | 1,233 | 41.5 % | 12.3 % | 176 |
| B | 1,327 | 45.1 % | 8.1 % | 142 |
| D | 1,337 | 59.9 % | 5.5 % | 124 |
| compressed | 1,329 | 51.2 % | 7.5 % | 128 |
| compressed_further | 1,493 | 44.9 % | 11.7 % | 146 |

每个机场的数在同一 `summary.json` 里（键 `KMSY`、`KRDU`、`KSJC`、`KSMF`、`KSTL`）。

## 被取代的读数

- 单机 `outputs/learning/POOLED/baselines/optimizer_test_20261115/`（it1000，旧终端速度规则）和
  `optimizer_test_20261108/`（IPOPT 3000）；
- 多机 `outputs/optimization/POOLED/test_windows_it1000_20261115/`（it1000，旧终端速度规则）。

`../baselines_comparison.*` 和 `../windows_comparison.*` 的 Optimization 一行已按本文填入（2026-11-16）。
