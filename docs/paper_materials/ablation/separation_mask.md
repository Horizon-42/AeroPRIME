# 多机控制（阶段 D）的消融：间隔掩码

状态：2026-11-18。LaTeX：`separation_mask.tex`（表 `tab:ablation-separation-mask`）。数字是手抄的，来自下面两个读数目录的
`summary.json`（`curves.start`），没有脚本。

**意图**
- 中：同一个训练好的模型，读数时加上和不加间隔掩码，看掩码能挡掉多少失去间隔，代价是什么。
- EN: Read the same trained model with and without the separation mask, to measure how many losses of separation the
  mask prevents and what it costs.

| 行 | 内容 |
|---|---|
| 不加间隔掩码 | D309 第 7 轮，速度掩码 `least-gap`，其他掩码照常 |
| 加间隔掩码 | 同一模型，速度掩码 `ifr-separation`（间隔掩码加速度下限，规则 D323） |

两行都用程序规则 `final-intercept-missed`，模型都是 `multi_d309_least_gap_from_d308_r11_20261115` 第 7 轮（sha256
c08ed8d0…）。这个模型是在没有间隔掩码的情况下训练的：表里只测读数时加掩码的作用。

**读数窗口**：validation 日（项目的 select 划分）的 1,500 个窗口，5,847 架受控飞机，每个窗口读 4 次（温度 1）；两行用
同一套窗口和随机数。

**数据来源**（`outputs/learning/POOLED/multi/`）
- 不加：`ceiling_d309_r7_no_separation_4draws_20261118/summary.json`
- 加：`ceiling_d323_start_4draws_20261118/summary.json`

| 行 | 降落 | 失去间隔 | 其他失败 | 4 次中至少降落一次 | 4 次都没降落（架） |
|---|---|---|---|---|---|
| 不加间隔掩码 | 96.52 | 3.00 | 0.48 | 98.36 | 96 |
| 加间隔掩码 | 95.99 | 2.69 | 1.32 | 98.60 | 82 |

前三列是 4 次读数的平均（分母 23,388 = 5,847 × 4）。其他失败：着陆失败、超时、动力学失败、落到别的跑道、触地。
- 不加：0.26 / 0.06 / 0.15 / 0.004 / 0.01
- 加：0.61 / 0.53 / 0.08 / 0.06 / 0.03

**读法和注意**
- 失去间隔少 0.31 点，降落少 0.53 点。多出来的失败主要是强制复飞以后飞不回来：着陆失败和超时。
- 4 次中至少降落一次的比例反而高 0.24 点；4 次都丢间隔的飞机从 88 架降到 42 架。
- 只有一个模型、一次 4 遍读数，没有区间。
