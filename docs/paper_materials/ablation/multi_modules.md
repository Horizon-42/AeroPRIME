# 多机控制（阶段 D）的消融：交通模块与联合模块

状态：2026-10-25。LaTeX：`multi_modules.tex`（表 `tab:ablation-multi-modules`），分两部分：
- (a) 交通模块：在读数时关掉。
- (b) 联合模块：在训练里去掉。

数字由 `scripts/ablation_numbers.py` 从已封存的运行目录读出，写在 `measured/ablation_numbers.json` 的
`multi_modules` 一项。重新生成（`conda activate aeroviz` 之后）：`python docs/paper_materials/ablation/scripts/ablation_numbers.py`。

**名称。** 论文里的 validation 日就是项目的 select 划分（目录和 JSON 键名仍是 `select`）。项目另有封存的 val 划分，它不是论文里的 validation。

**caption 只写读表需要的**（表里是什么、每格是什么、符号）。做法和定义写进正文，见各节的“正文要交代”。

## 共同的做法

**读数窗口**：validation 日的 1,500 个真实交通窗口（种子 2035）。
- 五个机场，每个机场 5、10、20 min 三种时长各 100 个。
- 共 5,924 架受控飞机，每个窗口 1 到 6 架以上。
- 窗口里到达的飞机由模型指挥，其余飞机按记录的航迹飞。
- 表中所有模型读的都是这同一套窗口，用同一套随机数。

**两个比例**，分母都是受控飞机架数：
- 降落：评估包判定降落。
- 失去间隔：受控飞机与另一架飞机的间距低于间隔规则，且由它负责。

**正文要交代**（caption 里不写）
- 窗口：五个机场，5、10、20 min，共 5,924 架受控飞机；其余飞机按记录的航迹飞；所有模型用同一套随机数。
- 失去间隔：低于间隔规则且由这架飞机负责。
- (a)：训练好的模型是多机训练 28 轮之后的（没有联合模块）；关掉 = 交通模块输出置零；起点是阶段 C 的模型。自助法按窗口重抽样 2,000 次。
- (b)：两次训练从同一起点出发，联合模块的输出层从零开始，所以第一轮采样相同。

**两部分共同的训练方法**：标准 GRPO，组权重 spread，冲突记功。
- 每轮 1,000 个训练窗口，每个窗口采样 8 遍。
- 学习率：先验 1e-5，交通模块 1e-4。
- 起点都是阶段 C（单机后训练）的最好一轮：`post/post_grpo_spread_r24_20261018` 第 19 轮。

## (a) 交通模块：读数时关掉

**意图**
- 中：同一个训练好的模型，只把交通模块的输出置零再读一次，看模型的表现有多少靠"看其他飞机"。再和多机训练开始前的模型比，看多机训练带来了多少。
- EN: Read the same trained model again with the traffic module's output set to zero, to measure how much of its
  performance comes from seeing the other aircraft; and compare with the model before multi-aircraft training, to
  measure what that training adds.

| 行 | 内容 | 意图（中 / EN） |
|---|---|---|
| 交通模块开 | 多机训练 28 轮之后的模型（文件里的第 27 轮，从 0 数起），原样读。这个模型没有联合模块 | 中：参照。EN: The reference. |
| 交通模块关 | 同一模型、同一套权重，交通模块输出置零：模型看不到任何其他飞机 | 中：去掉"看其他飞机"的能力。EN: Removes the ability to see the other aircraft. |
| 多机训练的起点 | 阶段 C 的模型（它的交通模块在单机后训练里练过），多机训练从它开始 | 中：多机训练之前的水平。EN: The level before multi-aircraft training. |

**数据来源**（`4dTrajectory/outputs/POOLED/multi/`）
- 三次读数、成对差和区间：`diagnose_d235_r27_20261022/summary.json`。
  - `reads.on / off / start`：三次读数。
  - `differences.on-off`、`on-start`：成对差和区间。
  - 表中的 Δ 是"减去交通模块开"，所以符号与文件里的相反。
- 读取设置：`diagnose_d235_r27_20261022/config.json`。
  - 读的是 `multi_d234_conflict_credit_20261019` 的第 27 轮。
  - 起点：`post_grpo_spread_r24_20261018` 第 19 轮。
  - 自助法：按窗口重抽样 2,000 次，95 % 区间。
- 训练好的模型：`multi_d234_conflict_credit_20261019/round_27/checkpoint.pt`。
  - "交通模块开"的读数与这一轮 `round.json` 里记录的 validation 读数完全相同（`readouts/2026-10-19_d235_conflict_credit.zh.md` §5.1）。

**读法和注意**
- **关掉交通模块**：降落 −7.1 点，失去间隔 +6.9 点，区间都远离 0。比多机训练的起点还差 4.7 点（off − start，区间 [−5.7, −3.7]）。
  - 我的读法：多机训练后的模型大量依靠看其他飞机，而且比起点更依赖它。
- **第 27 轮是挑出来的**：它是第 0–41 轮里 validation 降落最高的一轮（用来做诊断），所以"开"的数字略偏高。
  - 和起点比的 +2.4 点里，有一部分来自这种挑选。
  - "开"与"关"是同一个模型，这个差不受挑选影响。

## (b) 联合模块：训练里去掉

**意图**
- 中：两次训练从同一个起点出发，设置完全相同，只差有没有联合模块，看"读对其他受控飞机将要说的话"能否减少失去间隔。
- EN: Two trainings from the same start with the same settings differ only in the joint module, to see whether
  reading what the model is about to say to the other controlled aircraft reduces losses of separation.

| 行 | 内容 | 意图（中 / EN） | 数据目录（`4dTrajectory/outputs/POOLED/multi/`） |
|---|---|---|---|
| 无联合模块 | 第一版模型：只有交通模块 | 中：对照。EN: The control. | `multi_d234_conflict_credit_20261019`，第 0–5 轮 |
| 有联合模块 | 第二版模型：交通模块旁边加联合模块（6 个头，输出层初始为零）；其余设置相同，种子相同（2038） | 中：联合模块单独的作用。EN: The effect of the joint module alone. | `multi_d242_v2_control_20261022`，第 0–5 轮 |

**数据来源**
- 每轮的读数：`<目录>/round_<k>/round.json` 的 `selection_readout`。表中第 1–6 轮即文件的第 0–5 轮。
- 第一轮的采样相同：`multi_d242_20261022.run/round0_check.txt`（"batches the same 136, different 0"）。
  - 联合模块的输出层从零开始，所以第一次更新之前两边说的话完全一样。
  - 两次训练从第一次更新起才开始不同。
- 起点在同一套窗口上的读数：`multi_d232_grpo_spread_20261018_start/start_read.json`，86.5 / 12.0。

每轮的读数（降落 % / 失去间隔 %）：

| 轮 | 1 | 2 | 3 | 4 | 5 | 6 | 平均 |
|---|---|---|---|---|---|---|---|
| 无联合模块 | 86.4 / 12.1 | 86.1 / 12.4 | 86.5 / 12.2 | 86.0 / 12.7 | 86.5 / 12.2 | 86.5 / 12.2 | 86.3 / 12.3 |
| 有联合模块 | 86.0 / 11.9 | 86.6 / 11.7 | 86.3 / 11.7 | 86.8 / 11.3 | 86.2 / 12.0 | 86.7 / 11.9 | 86.4 / 11.7 |

**读法和注意**
- **失去间隔**：有联合模块的一边六轮都更低，平均低 0.6 点。
- **降落**：平均只高 0.1 点。
- **差别都小于一次读数的成对区间宽度**：(a) 的区间半宽约 0.8–1 点。只有一个种子，没有区间：同一次训练的各轮不是独立样本。
  - 我的读法：联合模块的作用测不出，至多是失去间隔的小幅下降。
- **正式活动用了联合模块**：之后的正式活动（`multi_d241_v2_from_d235_20261022`）用的是第二版模型，这是用户的选择（2026-10-22）。

## 两部分为什么用这两个读数

- **(a) 是读数时的消融**：同一个模型、同一套权重，只改一个模块的输出。这样差别只来自这个模块，不受训练随机性影响。
- **(b) 是训练时的消融**：联合模块的输出层初始为零，训练之前关掉它等于什么都没做。所以只能比较有它和没有它的两次训练。
