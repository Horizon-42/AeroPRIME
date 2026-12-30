# 多机测试窗口上的方法对比（论文用）

状态：2026-11-16（Optimization 一行填入）。LaTeX：`windows_comparison.tex`。两层模型一行留空，等它的测试读数。

| 方法 | real 降落 | real 失去间隔 | real 时间 (s) | augmented 降落 | augmented 失去间隔 | augmented 时间 (s) |
|---|---|---|---|---|---|---|
| 两层模型 | | | | | | |
| Optimization†‡ | 53.2 | 5.7 | 20.5 | 48.6 | 9.0 | 30.0 |
| MAIFormer | 3.2 | 18.2 | 0.151 | 3.0 | 26.0 | 0.155 |
| MAIFormer + 跑道† | 9.2 | 18.4 | 0.154 | 8.1 | 26.2 | 0.163 |

降落、失去间隔：受指令飞机的比例（%）。时间：每个窗口的平均墙钟时间（s）。† 知道实际降落跑道（飞完才知道）。‡ 时间是每个窗口自己一次联合求解的墙钟时间（CPU，单进程），口径与 MAIFormer 的吞吐平均不同，见下。

## 正文要交代

- 窗口集：`outputs/learning/POOLED/multi/test_windows_v24_20261115`（规则 4 重建后的版本，写出 17:15 UTC），test 划分；
  real 1500 个窗口、6142 架受指令飞机；augmented 1500 个窗口、6719 架。
- 一架飞机的结局：在它降落结局所在行之前对一次失去间隔负责，记“失去间隔”，否则记它的降落结局；“降落”只算 landed。
- 时间的口径：一次读数从开始到结束的墙钟时间（含载入模型、重建窗口、评判）除以 1500 个窗口；GPU（RTX 4060）上一次前向
  最多 512 个窗口一起算，所以这是吞吐意义下的平均，不是单个窗口单独算的延迟。优化器的时间以后按它自己的口径（每个窗口一次
  求解）填，正文要说清两者口径不同：优化器每个窗口一次联合求解（单进程，CPU），平均 real 20.5 s、augmented 30.0 s，中位数 1.9 s、2.1 s（少数窗口解得很久，拉高均值）；整次读数 10 个进程并行（i5-12400），1,500 个窗口连同回放和评判 real 用了 4 h 03 min、augmented 5 h 08 min，吞吐平均每个窗口 9.7 s、12.3 s。
- 每个窗口所有飞机都降落的比例：MAIFormer real 0.1 %、augmented 0.0 %；+ 跑道 real 0.2 %、augmented 0.0 %；Optimization real 18.0 %、augmented 14.0 %。
- Optimization 没解出的飞机（算作没降落）：real 570 架（9.3 %）、augmented 716 架（10.7 %）。按跨度和增广种类分的数见 `optimizer/README.md`。

## 来源与核对

- 读数：`outputs/learning/POOLED/baselines/test_windows_v24_20261115/{maiformer_rel,maiformer_rwy}_{real,augmented}/summary.json`
  的 `all/all/all`（`landed_share`、`lost_separation_share`）；代码 two-tier2 `bd2a69d0`，2026-11-15 19:17–19:33，每个模型每个
  列表读一次（账本 `baseline_windows_<list>`）。MAIFormer = `maiformer_rel_v24_20261106`，MAIFormer + 跑道 = `maiformer_rwy_v24_20261107`。
- 时间：`~/maiwin_runs2/chain.log` 的 START/END：227、232、231、244 s。
- Optimization：`outputs/optimization/POOLED/test_windows_it1000_20261116/{real,augmented}_tracks/judged/summary.json` 的 `all/all/all`；recipe `optimizer/recipe_traffic_windows_it1000.json`；代码 two-tier2 `5cd858f3`，2026-11-16 11:04–20:15 UTC 在 .106 上算，拷回本机逐文件校验 sha256；账本 `optimizer_windows_{real,augmented}_edeea461…`。时间：`{real,augmented}/run/summary.json` 每个窗口的 `joint.windowWallS`；吞吐由 `test_windows_it1000_20261116.run/chain.log` 的步骤时间算。11-15/16 的上一次读数（旧的入口速度规则：real 51.4/5.6，augmented 47.3/9.4）已被取代。
- 上午在重建前的窗口集上的读数（已作废，`*.superseded-rule4-20261115T181747Z`）：3.3/17.9、3.1/26.0、9.2/18.3、8.1/26.1。
