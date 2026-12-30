# 先验（阶段 B）的模型大小：一次留出（B22）

状态：2026-11-01 读数。本机没有 pdflatex，.tex 没有编译过（只按字数估过表宽，约与 `prior_cv.tex` 的尺寸表一样宽）。LaTeX：`size_holdout.tex`，一张表 `tab:prior-size-holdout`。配套的学习率图和范围测试表：
`learning_rate_selection.tex`（`fig:prior-lr-range`、`tab:prior-lr-range`），说明见 `learning_rate_selection.md`。

**这不是交叉验证。** 这是一次留出：五个机场的训练日训练，五个机场的 validation 日打分，只有一个划分。
`ablation/prior_cv.tex` 里的旧表 `tab:ablation-prior-size` 是留出机场的交叉验证（五折，每折留一个机场）。两张表的做法不同，
数也不能互相比。

**与旧表的关系。** 本表在新标注（句子 v24，`instruction_language/v24_20261101`）上回答旧表 `tab:ablation-prior-size`
的问题（选多大的模型），取代它在新标注上的用处。旧表和 `prior_cv.tex`、`prior_cv.md` 一字未改；旧表是标注 v19 上的结果。

**名称。** 论文里的 validation 日就是项目的 select 划分（目录和 JSON 键名仍是 `select`，如 `select_loss_per_step`）。
项目另有封存的 val 划分，它不是论文里的 validation，它的数不进表，只写在本文末尾。

**caption 只写读表需要的**（表里是什么、每格是什么、符号）。做法、定义、计数和选择规则写在“正文要交代”。

## 意图

- 中：标注换了（v24），以前的尺寸结论只算证据。五种大小各用自己的学习率（范围测试选出），在同一次留出上比较，选出新的基础模型。
- EN: The labels changed, so the earlier size result is evidence only. Each of the five sizes, at its own learning rate
  from a range test, is compared on one holdout, and the new base is chosen.

## 数据来源

运行目录（只读，`SHA256SUMS` 74 个文件）：`4dTrajectory/outputs/POOLED/prior/prior_holdout_b2_20261101/`，下文简写为 `<目录>`。
代码：two-tier2 `5336964c`、`5fb6df23`、`9e792622`（活动记录的 `git.head` 是 `9e792622`，工作区干净）；运行器
`learning/ts_transformer/experiments/prior_holdout.py`，训练 `prior/train.py`。中文读数：
`docs/learning/ts_transformer/two_tier/readouts/2026-11-01_b22_holdout.zh.md`。设计：`prior.md` D261。

每一格的来源（每格都对照源文件核过一次）：

| 列 | 来源 | 表中的值 |
|---|---|---|
| $d$、$L$、$h$、$d_{\mathrm{ff}}$ | `<目录>/<c>/s1337/config.json` 的 `model_config.d_model / layers / heads / feedforward` | A 128/4/4/512，B 192/2/6/768，C 192/4/6/768，D 192/8/6/768，E 256/4/8/1024；与旧表 `tab:ablation-prior-size` 相同 |
| Parameters | `choice.json` 的 `runs.<c>.1337.parameters`（与 `config.json` 的 `parameters` 相同） | 985,005；1,275,821；2,165,549；3,945,005；3,804,845 → 0.99 / 1.28 / 2.17 / 3.95 / 3.80 M，与旧表相同 |
| $\eta$ | `choice.json` 的 `lr_range.<c>.chosen_learning_rate`（= `config.json` 的 `train_config.learning_rate`，两个种子相同） | 3.878e-3、2.659e-3、3.878e-3、1.823e-3、1.823e-3 |
| Validation loss，种子 1337 / 2024 | `choice.json` 的 `runs.<c>.<种子>.score`；= `<c>/s<种子>/history.json` 里最小的 `select_loss_per_step` | A 1.02553 / 1.02487；B 1.04921 / 1.05156；C 1.06176；D 1.11890；E 1.10035 |
| 括号里的最好轮 | `runs.<c>.<种子>.best_epoch`（= `history.json` 的 `best_epoch`） | A 119 / 116；B 117 / 116；C 74；D 48；E 45 |
| s/epoch | `<c>/s1337/history.json` 的 `epochs[].seconds` 的平均（= `runs.<c>.1337.seconds` ÷ 120） | 15.81、18.05、25.99、41.87、36.62 |
| 加粗 | `choice.json` 的 `chosen` = `A`，`within` = `["A"]` | |

## 正文要交代（caption 里不写）

- **一次留出，不是交叉验证。** 数据按运行日分（`data/day_split_20260924.json`）：53 个训练日、9 个 validation 日（项目的
  select），五个机场合在一起。训练 39,815 句，validation 5,983 句（`config.json` 的 `sentences`）。测试日封存，val 日不读。
- **数据。** 标注 v24（`instruction_language/v24_20261101`），执行器 v31（`executor/v31_20261101`），行间隔 Δ = 4 s；
  选择集 `landed`（标注句本身能降落、观测航迹无故障的句子）。
- **五种配置。** A、C、E 只改宽度，B、C、D 只改层数；头宽都是 32，前馈都是宽度的 4 倍。
- **每种配置的学习率由它自己的范围测试选出**（方法见 `learning_rate_selection.md`）。
- **训练，所有配置相同：** AdamW，weight decay 0.01，dropout 0.1，梯度裁剪 1.0；每批最多 16,384 个填充后的行；
  学习率先在 500 步里线性升到 $\eta$，再按余弦降到 0（第 120 轮的最后一步）；120 轮全部训练，保留 validation 损失最小那一轮的权重。
- **损失。** 每个要预测的句子行上，五列（跑道、航向、高度、角度、速度）标注词的交叉熵相加，再除以行数（“per step”，一步就是一行）。
  训练和 validation 用同一个定义。
- **种子。** 先用种子 1337 跑五种；损失最好的两种（A、B）再用种子 2024 跑一次，其他设置不变。
- **选择规则（prior D40，D261 沿用）。** 种子尺度 = 两个种子的损失差中较大的那个：A 差 0.0007，B 差 0.0024，所以是 0.0024
  （`choice.json` 的 `seed_scale` = 0.002355）。在种子 1337 的损失不超过最好值加两倍种子尺度（1.0255 + 0.0047）的配置里，
  选参数最少的。只有 A 在这个范围内（B 高 0.024，约 10 个种子尺度），所以选 A。
- **时间。** 一块 RTX 4060（`configurations/hardwares.md`）；各次训练在 GPU 上依次运行，没有同时跑（由各运行的开始时间和总时长核对）。
  每轮的时间包括一次训练和一次 validation 损失计算。
- **选中的运行 `A/s1337` 就是基础模型**，不再另外训练。

## 读法和注意

- **越小越好，与旧的交叉验证方向一致但更明显。** A < B < C < E < D。C 比 A 高 0.036，E、D 高 0.075、0.093，都远大于种子尺度 0.0024。
- **大的模型过拟合。** C、D、E 最好的轮分别是 74、48、45，之后 validation 损失回升：到第 120 轮是 1.0699、1.2227、1.1743
  （最好时 1.0618、1.1189、1.1003）。A、B 到第 119、117 轮才最好，第 120 轮是 1.0255、1.0492，几乎不再变。
- **为什么每种配置用自己的学习率。** 在 C 的学习率上训练别的大小不公平：以前 A 用 C 的学习率时停在轮数上限（D261 的理由）。
  这里五种都训满 120 轮，没有早停。
- **学习率的选择有约 ±0.1 个数量级的浮动。** 据中文读数，A 的范围测试在正式运行前的一次检查运行里选了 3.0e-3，正式运行是 3.9e-3（GPU
  计算不是逐位确定的；检查运行的文件不在运行目录里，这个 3.0e-3 本文没有核对）。表中是正式运行的值。
- **与旧表的数不能比。** 旧表的损失约 1.41 是标注 v19、留出机场、恒定学习率 3e-4、早停的结果；本表约 1.03–1.12 是标注 v24、
  同五个机场的 validation 日、各自学习率加余弦的结果。旧表里 A、B 与 C 打平（基础模型保持 C），本表里 A、B 都明显好于 C，选 A。
- **本表没有降落率。** 降落率只在封存的 val 上对选中的模型读了一次（见下）；五种配置在 validation 日上没有做闭环生成。

## 封存的 val（不是论文的 validation，不进表）

选中的基础模型 `A/s1337` 在封存的 val 划分上读了一次（用户允许），读数在 `<目录>/val/`：

- 教师强制损失：每步（每行）**0.935**（`val/validation/readout.json` 的 `teacher_forced.pooled.loss_per_step` = 0.93482）。
- 闭环自由生成的降落率：**96.5 %（1,874 / 1,942）**（`val/free_generation/readout.json` 的 `inside` 各机场、各类航班的
  `outcomes.landed` 之和 ÷ `sentences` 之和；每个机场 200 个航班 × 2 句，种子 1337）。
- 正文若引用，要写明这是封存的 val，只读了一次，与表中的 validation 日不是同一批数据。
