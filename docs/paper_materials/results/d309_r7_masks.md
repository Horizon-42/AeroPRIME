# D309 r7 在测试窗口上：加开 mask 的读数与结果位置

D309 r7（两层模型，stage D 第 7 轮）在测试日固定窗口集 `test_windows_v24_20261115` 上，用同一个程序
`./py -m evaluation.windows.two_tier` 读三种设置，每种设置对 `real`、`augmented` 两个列表各读一次，并写出多机航迹
（2026-11-18，用户要求：“separation mask 和 procedure mask 分别开启 生成航迹并记录 用同一个脚本”）。
目录格式和读法见 `multi_tracks.md`；不加 mask 的完整报告见 `d309_r7_test.md`。

## 结果

比例的分母是模型实际飞的飞机（没被接管的 18 架不计入）。real：1500 个窗口，6,142 架受指令飞机，飞了 6,124 架；
augmented：1500 个窗口，6,719 架，飞了 6,701 架。

| 设置 | procedure rules | 速度 mask | real 着陆 % | real 失去间隔 % | augmented 着陆 % | augmented 失去间隔 % |
|---|---|---|---|---|---|---|
| campaign 自己的（不加） | `final` | `least-gap` | 96.93 | 2.55 | 93.46 | 5.75 |
| full procedure mask | `full` | `least-gap` | 96.16 | 2.68 | 92.78 | 5.75 |
| separation mask | `final-intercept-missed` | `ifr-separation` | 96.78 | 2.22 | 91.96 | 6.24 |

- full procedure mask：打开 `full` 规则（规则 1–6），`final` 的规则照常开着；速度 mask 不变。
- separation mask：代码规定 `ifr-separation` 只能和 procedure rules `final-intercept-missed` 一起用
  （`vocabulary.masks.speed.require_speed_mask`：规则 14 把复飞保持在复飞高度、直飞）。所以这一行同时换了 procedure
  rules，不是只开 separation mask。D324 训练用的也是这个组合。
- D309 训练时用的是第一行的设置；后两行是读取时才换的 mask，模型没有在这些 mask 下训练过。
- 第一行的两个目录由 298f30bd 写出，那时还没有 `--speed-mask`，`config.json` 的 `source` 里没有 `speed_mask` 字段（就是
  campaign 的 `least-gap`）。
- 第一行与 `d309_r7_test.md` 里 `campaign_test` 的读数相同（同一套读取代码，`campaign/multi_list_read`）。

## 结果位置

都在 `outputs/learning/POOLED/multi/test_tracks_d309_r7_20261118/` 下（`outputs/` 不进 git）：

| 设置 | real | augmented | 账本 reader |
|---|---|---|---|
| campaign 自己的 | `real/` | `augmented/` | `two_tier_windows_{real,augmented}` |
| full procedure mask | `real_full/` | `augmented_full/` | `two_tier_windows_{real,augmented}_full` |
| separation mask | `real_separation/` | `augmented_separation/` | `two_tier_windows_{real,augmented}_final-intercept-missed_ifr-separation` |

- 数字取自每个目录 `readout.json` 的 `test.all.all.all`（`landed_share`、`lost_separation_share`、`flown`）；按机场、
  span、kind 的分项在同一个文件里。每架飞机的结果和航迹在 `aircraft.jsonl` + `tracks.npz`（读法见 `multi_tracks.md`）。
- `smoke_separation/`：separation mask 在 KRDU select 日上的小规模试跑（24 个窗口，87 架，着陆 93.1 %，失去间隔
  5.7 %），不读测试日、不占读取次数，只用来确认能跑。
- 运行脚本与日志：`outputs/learning/POOLED/multi/test_tracks_d309_r7_20261118.run/`（`chain.sh` 跑前两个目录，
  `masks.sh` 跑其余；`*.log` 每个读取一份）。代码：two-tier2 298f30bd（`chain.sh`）、f99cc430（`masks.sh`，加了
  `--speed-mask`）。
- 跑完的目录只读，`SHA256SUMS` 覆盖每个文件。测试读数每种设置只读一次，不要重跑。
