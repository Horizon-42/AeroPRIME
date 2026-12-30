# 先验（阶段 B）的消融：留出机场交叉验证

状态：2026-10-26（表 2 的 A、B、D 补齐）。LaTeX：`prior_cv.tex`，含两张表：
- 表 `tab:ablation-prior-steps`：设计逐步消融。
- 表 `tab:ablation-prior-size`：模型大小（宽度和深度，A–E 五种配置）。

配置编号按宽度、再按层数排（用户 2026-10-25）。设计文档和 B21 的目录、记录、Training 集都用这套编号；B21 之前的活动保留当时的编号，对照见表 2 一节。

**名称。** 论文里的 validation 日就是项目的 select 划分（目录和 JSON 键名仍是 `select`）。项目另有封存的 val 划分，它不是论文里的 validation。

**caption 只写读表需要的**（表里是什么、每格是什么、符号）。做法和定义写进正文，见各节的“正文要交代”。

数字由 `scripts/ablation_numbers.py` 从已封存的运行目录读出，写在 `measured/ablation_numbers.json`。
重新生成（只读 JSON，不占 CPU/GPU；在 `aeroviz` 环境里运行，Python 3.12）：

```bash
python docs/paper_materials/ablation/scripts/ablation_numbers.py
```

## 共同的做法

**留出机场交叉验证（5 折）。** 每折用四个机场的 train 日训练先验，在第五个机场（留出机场）的 validation 日做闭环自由生成：
- 抽 200 个航班（种子 1337），每个航班生成 2 句。
- 执行器飞出轨迹，评估包判定是否降落。

**只统计选择集内的航班。** 选择集：标注句本身能降落、观测航迹无故障的航班。
- 每行 1,872–1,924 句。
- 标注变了，选择集也会稍变，所以每行的分母略有不同。

## 表 1　设计逐步消融（配置 C，种子 1337）

**意图**
- 中：每次只加一个设计改动，看留出机场（模型没见过的机场）的降落率是否提高，从而说明每个改动各自的作用。
- EN: Each row adds one design change, so the change in the landing rate at an unseen airport shows what that change
  alone contributes.

| 行 | 改动 | 意图（中 / EN） | 数据目录（`4dTrajectory/outputs/POOLED/prior/`） |
|---|---|---|---|
| 1 | 初始设计：标注 v17（五边上的横向修正对准观测航迹）；横向偏移输入按 1 km 尺度；连续 3 轮 validation 损失不降就停，最多 30 轮；有跑道近期着陆数输入 | 中：起点。EN: The starting design. | `prior_b15_20261013/A_full_s1337` |
| 2 | 标注 v18：五边上的横向修正对准跑道中心线（vocabulary D201） | 中：先验只看得到中心线、看不到观测航迹，标注应对准它看得到的东西。EN: The prior sees the centreline, not the observed path, so the labels should aim at what it sees. | `prior_b16_20261013/A_full_s1337` |
| 3 | 横向偏移输入改为 100 m 尺度，与下滑道高度输入相同（prior D204） | 中：降落对横向和垂直要求同样的精度，输入应有同样的分辨力。EN: The landing gates ask for the same accuracy across and in height, so the inputs should resolve both alike. | `prior_lateral100_20261013/A_full_s1337` |
| 4 | 标注 v19：五边上的垂直修正对准公布下滑道，并延续到跑道入口（vocabulary D203） | 中：先验看到的是下滑道高度，标注应对准下滑道；以前标注在观测航迹结束后不再修正，入口处偏高。EN: The prior sees the height above the glidepath, so the vertical corrections should aim at the glidepath, on to the threshold. | `prior_b19_20261014/A_full_s1337` |
| 5 | 更长的训练：连续 15 轮不降才停，最多 150 轮（prior D205） | 中：3 轮的耐心让训练过早停下，量的是噪声而不是收敛。EN: A patience of 3 epochs stopped training on noise, not at convergence. | `prior_b20_20261014/A_full_s1337` |
| 6 | 去掉跑道近期着陆数输入（prior D206），即最终设计 | 中：用户的理由是更好的泛化；这个输入还把轻型飞机的着陆算进去，把客机引向轻型机跑道（KRDU）。EN: For better generalisation (the user's reason); the count also counted light aircraft and sent airliners to a light-aircraft runway. | `prior_b21_20261014/C_full_s1337` |

第 1–5 行的目录是 B21 之前的活动，用旧编号：那里的 `A_full_s1337` 就是配置 C。

每折的文件：
- `<目录>/<机场>/free_generation/readout.json`：表中的数取自其 `inside.<机场>` 一项，降落句数 ÷ 句数。
- `<目录>/<机场>/config.json`：训练设置。
- `<目录>/<机场>/history.json`：训练轮次。

**正文要交代**（caption 里不写）
- 模型：配置 C（表 2），一个种子 1337。
- 初始设计：横向偏移输入按 1 km 尺度；连续 3 轮不降就停，最多 30 轮；有各候选跑道近期着陆数的输入。各行的改动见上表。
- 每折：四个机场训练，第五个机场的 validation 日上闭环生成，200 个航班 × 2 句；评估包判定飞出的轨迹是否降落。
- 只统计选择集内的航班（每行 1,872–1,924 句，分母随标注稍变）。

**读法和注意**
- **执行器相同。** 第 1 行用执行器构建 v22，第 2–3 行用 v23，第 4–6 行用 v24。三个构建的参数相同（参数摘要都是 `6e1027dd…`），只是各自对应的标注不同。所以各行之间的差别来自标注和先验本身。
- **第 5 行只跑了三折**（KMSY、KRDU、KSJC），之后被第 6 行的活动取代，所以它没有 All。表里的 Common 列是每一行都有的这三折上的降落率，行与行之间按它比（`measured/ablation_numbers.json` 的 `pooled_common`）：
  - 第 1–3 行：39.9 %（447 / 1,120）、36.2 %（411 / 1,134）、81.0 %（919 / 1,134）
  - 第 4 行 87.9 %（1,027 / 1,168）
  - 第 5 行 90.4 %（1,056 / 1,168）
  - 第 6 行 91.6 %（1,070 / 1,168）
  - 按五折的 All 比，第 4 → 6 行像是加了 7.4 点；同样三折上是 3.7 点（第 5 行 +2.5，第 6 行 +1.2）。
- **第 6 行与第 5 行只差一个输入**，但差别在种子误差之内（见表 2：同一配置换种子，KRDU 差 19 点）。
  - 同一设置在另一份代码构建上重跑过两折（`trial_no_landings_20261014/A_no_landings_s1337`）：KMSY 91.9 %、KRDU 91.2 %，合计 91.6 %（705 / 770）。
  - 第 6 行这两折是 89.9 %（692 / 770）。
  - 所以同一设置重跑一次，也会差约 2 点。
- **第 2 行比第 1 行低**（KMSY 53.8 → 29.3）：这一步单独没有带来提高。我的读法：第 2 行让标注对准中心线，第 3 行才让模型的输入分辨得出离中心线几十米的偏差，所以两步要一起看。
- **训练轮次。**
  - 第 1–4 行：各折在 17–30 轮停下。
  - 第 5–6 行：各折在 111–136 轮停下，没有一折到 150 轮上限。
- **只有第 6 行的模型能被现在的代码重新打开**（checkpoint 格式 v10）。第 1–5 行是 v8 / v9 格式，表中的数是当时写下的读数。

## 表 2　模型大小（最终设计）

**编号。** 按宽度、再按层数（用户 2026-10-25）。设计文档（prior D40、§5、O32）和 B21 的目录、记录、Training 集已改成这套编号（2026-10-25）。B21 之前的活动保留当时的编号：当时的 A 是 C，B 是 A，C 是 E，D 是 C 加强正则。

| 配置 | 宽度 / 层数 | 运行目录 |
|---|---|---|
| A | 128 / 4 | `prior_sizes_20261025/A_full_s1337`（prior O32） |
| B | 192 / 2 | `prior_sizes_20261025/B_full_s1337`（prior O32） |
| C | 192 / 4 | `prior_b21_20261014/C_full_s1337`，选中的配置 |
| D | 192 / 8 | `prior_sizes_20261025/D_full_s1337`（prior O32） |
| E | 256 / 4 | `prior_b21_20261014/E_full_s1337` |

A、B、D 是 2026-10-25/26 补做的（提交 a8537fbd，运行器 `prior_sizes`）：B21 的五折、种子 1337，设置与 B21 完全相同。
启动时核对过与 B21 同输入（句子 v19、执行器 v24、Δ = 4 s）、同行为（行为检查与 B21 开始时的答案相同，只差 B21
没定义的配置）、同数据（数据身份与 B21 的 C 相同，只差不再比较的 `landings`），所以和 C、E 放在一张表里。
目录已写校验和（`SHA256SUMS`）并设为只读。

表 1 的各行都是配置 C（第 1–5 行的旧目录里叫 `A_full_s1337`）。

**意图**
- 中：在最终设计上比较不同大小的模型：A、C、E 只改宽度（头宽固定 32，前馈是宽度的 4 倍），B、C、D 只改层数；用 C 的第二个种子量出种子误差，看大小的差别是否超过随机波动。
- EN: At the final design, compare model sizes: A, C and E change only the width (heads 32 wide, feed-forward four
  times the width), B, C and D only the depth; a second seed of C measures the seed spread, to see whether the size
  matters beyond chance.

| 行 | 意图（中 / EN） |
|---|---|
| A | 中：更窄，看小一些是否就够。EN: Narrower: is less enough? |
| B | 中：更浅。EN: Shallower. |
| C | 中：选中的配置，参照。EN: The chosen configuration, the reference. |
| D | 中：更深。EN: Deeper. |
| E | 中：更宽，看大一些是否更好。EN: Wider: is more better? |


**数据来源**
- 网络设置：各自一折 `config.json` 的 `model_config`；其余设置（dropout 0.1、AdamW、学习率、批大小、停训规则）都相同（`train_config`）。
- 降落率：同表 1，`<臂>/<机场>/free_generation/readout.json`，五折合计。每折的数在 `measured/ablation_numbers.json`。
- A、B、D 的留出损失和参数数：`prior_sizes_20261025/sizes.json`，`arms.<臂>.score`（五折平均）和 `folds`。
- C、E 的留出损失、参数数和选择结果：`prior_b21_20261014/choice_configuration.json`。其中：
  - `arms.<臂>.score`：五折平均。
  - `folds`：每折的值。
  - `seed_scale` = 0.021，`chosen` = C。
- 参数数按最终设计数：C、E 取自 `choice_configuration.json`，A、B、D 取自 `sizes.json`（985,005、1,275,821、3,945,005，与 `scripts/prior_configurations.py` 数的相同）。
- 种子 2024（`prior_b21_20261014/C_full_s2024`）只用来量种子误差（0.021），不进表。

**正文要交代**（caption 里不写）
- 头宽都是 32，前馈都是宽度的 4 倍，所以只改宽度时头数和前馈跟着变；训练设置都相同（C 的学习率，没有按大小调）。
- 留出损失：每个句子行上标注词的交叉熵，五列相加，在留出机场的 validation 日上平均，再对五折取平均。
- 选择规则：损失在最好的加两倍种子误差（0.042）以内的配置里，选参数最少的。种子误差 0.021 是 C 两个种子的损失之差。
- 停训规则对所有配置相同（连续 15 轮不降才停，最多 150 轮）；A 有三折、B 五折都停在 150 轮上限。
- 选择在 C 和 E 之间做（B21）；A、B、D 是并排读的，与 C 打平或更差，基础模型保持 C（用户 2026-10-26）。

**读法和注意**
- **A、B、C 分不出高低，变大更差。**
  - 损失（五折平均）：C 1.4067、A 1.4091、B 1.4159、E 1.4338、D 1.4378。A、B 比 C 高 0.002、0.009，不到半个种子误差；E、D 高 0.027、0.031，约 1.5 个种子误差。
  - 降落率：B 92.7 %、C 92.0 %、A 91.7 %、E 89.8 %、D 88.9 %。A、B、C 之差（最多 18 句）远小于 C 换种子的差（92.0 对 88.4 %）。
  - 按层数（B、C、D）和按宽度（A、C、E）看，方向一样：比 C 小的与 C 打平，比 C 大的变差。
- **按损失选配置**（prior D40）：在最好分数加两倍种子误差以内的配置中，选参数最少的。
  - C 选出时只比了 C 和 E：E 比 C 差 0.027，在 0.042 以内，规则上打平，所以选参数更少的 C。E 在五折上的损失都比 C 高。
  - 补齐后五种配置都在 C 的 0.042 以内；把这条规则用在五种上，会选参数最少的 A（prior O32）。用户 2026-10-26 决定基础模型保持 C：选择是在 C 和 E 之间做的，A、B、D 只为论文并排读。正文要说明 A、B 与 C 打平。
- **训练轮次随大小变**（每折的轮数 / 最好的一轮，KMSY / KRDU / KSJC / KSMF / KSTL）：
  - A：150/143、145/130、150/150、105/90、150/148
  - B：150/147、150/149、150/147、150/150、150/148
  - C：136/121、121/106、116/101、135/120、125/110
  - D：69/54、89/74、77/62、91/76、84/69
  - E：80/65、82/67、107/92、101/86、97/82
  - 大的模型早停（validation 损失更早不再下降）；A、B 多折到 150 轮上限时还在变好，它们的数可能偏保守。
- **A 在较早的一次交叉验证里也跑过**（B5，`prior_base_20261006/choice_configuration.json`，当时叫 B）：
  - 那次用的是旧标注 v12，停训规则是连续 3 轮不降就停、最多 30 轮。
  - 留出损失：C 1.381、A 1.406、E 1.360，种子误差 0.0022；A 比 C 差约 21 个种子误差，所以之后只跑 C 和 E（prior D40，用户 2026-10-13 决定）。
  - 这些损失与表中的不能直接比：标注不同，停训规则也不同。
  - 那次 A 比 C 高 0.025，小于现在的打平范围 0.042。
  - 那次 A 五折都停在 30 轮上限（其中四折最好的就是第 30 轮），C 只有两折到上限：A 是被截断的。现在给到 150 轮，A 与 C 打平。我的读法：主要差在训练长度；标注、执行器和输入也同时变了，没有单独分开。
  - 那次还有一种加强正则的配置（运行目录 `D_full_s1337`：C 的大小，dropout 0.2、weight decay 0.05），损失 1.383，与 C 相当，之后不再跑。
- **降落率比损失敏感。** C 的两个种子损失只差 0.021，但 KRDU 降落率差 19 点（88.9 对 69.9）。
  - 种子 2 在 KRDU 横向偏离中心线：越过入口时横向偏差超过 22.86 m 的占 17.3 %（`readouts/2026-10-15_b21_prior.zh.md`）。
  - 所以单个种子的单折降落率不宜单独下结论。
- **每个机场的降落率**（五折，%；KMSY / KRDU / KSJC / KSMF / KSTL）：
  - A：91.1 / 87.0 / 98.0 / 88.3 / 93.9
  - B：93.8 / 86.0 / 96.0 / 92.3 / 95.3
  - C 种子 1：90.9 / 88.9 / 95.0 / 93.1 / 92.1
  - C 种子 2：94.0 / 69.9 / 96.0 / 91.8 / 90.3
  - D：88.0 / 81.6 / 92.5 / 87.8 / 94.5
  - E：87.8 / 85.5 / 93.2 / 89.6 / 92.6
- **每个机场的留出损失**（同上顺序）：
  - A：1.2710 / 1.4601 / 1.0050 / 1.7770 / 1.5324
  - B：1.2498 / 1.5217 / 1.0375 / 1.7483 / 1.5224
  - C：1.2580 / 1.4776 / 1.0154 / 1.7573 / 1.5251
  - D：1.2665 / 1.4845 / 1.1109 / 1.7752 / 1.5518
  - E：1.2709 / 1.4891 / 1.0428 / 1.8023 / 1.5638
- **基础模型的 val 读数不在本表**：在五个机场上用配置 C 训练，在封存的 val 划分（不是论文的 validation）上读过一次，降落率 97.2 %。
