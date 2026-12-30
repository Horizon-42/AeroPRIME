# 多机航迹：目录与读法

测试日固定窗口集（`outputs/learning/POOLED/multi/test_windows_v24_20261115`，`real` 与 `augmented` 两个列表，各 1500
个窗口）上各方法飞出的多机航迹放在哪里、是什么格式、怎么读。数字见 `d309_r7_test.md`、`windows_comparison.md`。
以下路径都相对于仓库根目录；`outputs/` 不进 git。

## 一览

| 方法 | 目录 | 格式 | 判定 |
|---|---|---|---|
| 两层模型 D309 r7（campaign 自己的 mask：procedure rules `final`，速度 mask `least-gap`） | `outputs/learning/POOLED/multi/test_tracks_d309_r7_20261118/{real,augmented}` | `window-tracks-v1` | 模型飞行时自己判定，结果在每架飞机的 `extra` 里，汇总在 `readout.json` |
| 两层模型 D309 r7，full procedure mask（`--procedure-rules full`） | `…/test_tracks_d309_r7_20261118/{real,augmented}_full` | 同上 | 同上 |
| 两层模型 D309 r7，separation mask（`--speed-mask ifr-separation`，代码规定必须配 procedure rules `final-intercept-missed`） | `…/test_tracks_d309_r7_20261118/{real,augmented}_separation` | 同上 | 同上 |
| Optimization（轨迹优化，it1000） | `outputs/optimization/POOLED/test_windows_it1000_20261116/{real,augmented}_tracks` | `window-tracks-v1` | 通用判定程序的结果在 `judged/`（`summary.json`、`windows.jsonl`） |
| MAIFormer / MAIFormer + 跑道 | `outputs/learning/POOLED/baselines/test_windows_v24_20261115/maiformer_{rel,rwy}_{real,augmented}` | `baseline-windows-readout-v1`（较早的格式，只有位置） | 结果在 `summary.json`、`windows.jsonl` |

`_full`、`_separation` 两组 2026-11-18 跑完（`test_tracks_d309_r7_20261118.run/masks.sh`），读数见 `d309_r7_masks.md`。`maiformer_*.superseded-rule4-*` 是被取代的旧读数，不要用。

## 两层模型的目录（`window-tracks-v1` + 读数）

由 `./py -m evaluation.windows.two_tier` 写出（代码 two-tier2 298f30bd，加 mask 选项的版本为 f99cc430；说明见
`apps/evaluation/windows/two_tier.py` 文件头和 `docs/learning/ts_transformer/reference/runners.md` 的 R100）。飞法和判定
与 `campaign_test` 完全相同（同一个 `campaign/multi_list_read`），所以 `real`、`augmented` 的数字与
`test_reads_d309_r7_20261118/{real,augmented}` 一致（real 着陆 96.93 %、失去间隔 2.55 %，飞行的 6,124 架；augmented
93.46 % / 5.75 %，6,701 架）。每个目录：

- `config.json`：`schema` `window-tracks-v1`，`method` `two_tier`，`source` 是这次读取的完整记录（campaign、round、
  checkpoint 的 sha256、procedure rules、speed mask、窗口集和列表、代码 commit），`selection` 为 null，`crossing_wind`
  `none`（执行器无风飞行）。
- `aircraft.jsonl`：一行一个窗口，与列表同序。`place`（窗口在集合里的位置）、`extra`（机场、span、kind、窗口身份、
  各类失去间隔的步数）、`aircraft`：每架受指令飞机一项：
  - `key`：窗口里的飞机键（`flight_key`）；`flown`：模型是否飞了它（没接管的飞机 `false`，不进比例）；`track`：它在
    `tracks.npz` 里的行范围；
  - `extra`：`outcome`（`landed`、`lost_separation`、…，没飞的是 `not_flown: <原因>`）、`reward`、`go_arounds`、
    `given`（t0 之前已给的标注词行数）、`loss_kind` / `other` / `loss_step`（它负责的那次失去间隔：类别、对方、步）、
    `words`（从它的开始起每个 Δ 行说的词，词表列）、`runway_rows` / `go_around_rows`（每个 Δ 行之前生效的跑道编号，
    −1 表示还没有跑道；是否在复飞中；比 `words` 多一行：最后一个词之后）、`every`（一个 Δ 行等于几个 2 s 行）。
- `tracks.npz`：所有飞了的飞机的行，按上面的顺序拼接；每 2 s 一行，第 0 行是它的开始（t0，或之后加入的时刻）：
  - `positions [N,3]`：东、北、MSL 高度，机场坐标系，米；
  - `states [N,7]`：执行器坐标系（LAT、LON、ALT、SPEED、PSI、GAMMA、MASS），与位置-only 方法一样由位置推出
    （`baseline_judge.track_states`）；`load_factor [N]`；
  - `offsets [A+1]`：每架飞了的飞机的起止行。
- `windows.jsonl`、`readout.json`：与 `campaign_test` 写的相同（每窗口的结果行；按机场、span、kind 的汇总，`test`
  是飞了的飞机里的比例）。

通用判定程序 `evaluation.windows.judged` 不判这些目录（会按名字拒绝）：模型已在飞行中判过。

## 怎么读

```python
# 在仓库根目录：conda activate aeroviz；./py 启动 Python（带上各 lane 的路径）
from pathlib import Path
from evaluation.windows.tracks import read_tracks

config, windows = read_tracks(Path("outputs/learning/POOLED/multi/test_tracks_d309_r7_20261118/real"))
for window in windows:                       # TrackWindow: place, aircraft, extra
    for a in window.aircraft:                # AircraftTrack: key, flown, positions, states, load_factor, extra
        if a.flown:
            print(window.place, a.key, a.extra["outcome"], a.positions.shape)
```

Optimization 的 `*_tracks` 目录用同一个 `read_tracks` 读。MAIFormer 的目录是旧格式：`tracks.npz` 只有 `positions`
和 `offsets`，每架飞机的结果在 `windows.jsonl` 的 `aircraft` 列表里（`key`、`outcome`、`end_row`、`crossing`、
`separation`）。

## 保护

`test_tracks_d309_r7_20261118/` 下跑完的子目录只读，`SHA256SUMS` 覆盖其中每个文件（`sha256sum -c SHA256SUMS` 核对）。
不要改写或重跑：测试读数每个模型、列表、规则、开关只读一次（账本 `two_tier_windows_<list>[_<rules>][_<mask>]`）。
