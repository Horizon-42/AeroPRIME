# 先验（阶段 B）的学习率选择：范围测试（B22）

状态：2026-11-01 读数。本机没有 pdflatex，.tex 没有编译过（只按字数估过表宽，约与 `prior_cv.tex` 的尺寸表一样宽）。LaTeX：`learning_rate_selection.tex`，含一张图和一张小表：
- 图 `fig:prior-lr-range`：`holdout.pdf`（同目录还有 `holdout.svg`），(a) 五个范围测试，(b) 种子 1337 的 validation 损失随轮次。
- 表 `tab:prior-lr-range`：每个范围测试的数。

尺寸表在 `size_holdout.tex`（`tab:prior-size-holdout`），说明见 `size_holdout.md`。

**这不是交叉验证。** 图 (b) 和尺寸表都来自一次留出：训练日训练，validation 日打分。`ablation/prior_cv.tex` 的旧尺寸表
`tab:ablation-prior-size` 是留出机场的交叉验证；本文件和 `size_holdout.tex` 在新标注（句子 v24）上取代它回答“选多大的模型”，
旧文件一字未改。

**名称。** 论文的 validation 日 = 项目的 select 划分。封存的 val 不是论文的 validation，它的数不进图表（见 `size_holdout.md` 末尾）。

## 意图

- 中：大小不同的模型适合的学习率不同；用同一个学习率比较大小，对一部分大小不公平。所以每种大小先用范围测试选自己的学习率，再比较。
  这张图和表把这个选择交代清楚（用户 2026-11-01：“范围测试实验结论也保留好”）。
- EN: Models of different size suit different learning rates, so a size comparison at one shared rate is unfair to
  some sizes. Each size first gets its own rate from a range test; the figure and table show that choice.

## 数据来源

运行目录（只读）：`4dTrajectory/outputs/POOLED/prior/prior_holdout_b2_20261101/`，下文写 `<目录>`。

- 图：`docs/paper_materials/prior/holdout.{pdf,svg}`，由 `docs/paper_materials/prior/scripts/holdout_figures.py` 从 `<目录>`
  画出（只读 JSON）：
  ```bash
  python docs/paper_materials/prior/scripts/holdout_figures.py \
      4dTrajectory/outputs/POOLED/prior/prior_holdout_b2_20261101 docs/paper_materials/prior/holdout
  ```
  - (a) `<c>/lr_range/lr_range.json` 的 `rows`（`learning_rate`、`loss`），按下面的平滑公式平滑后画出；圆点是
    (`at_learning_rate`, `smallest_smoothed_loss`)；虚线在 `chosen_learning_rate`。
  - (b) `<c>/s1337/history.json` 的 `epochs[].select_loss_per_step`。纵轴只画 1.0–1.4，前几轮在轴外。

表 `tab:prior-lr-range` 每一格的来源（每格都对照源文件核过一次；平滑损失和最小值位置还用 `rows` 按代码的公式重算过，结果相同）：

| 列 | 来源（`<目录>/<c>/lr_range/lr_range.json`） | A / B / C / D / E |
|---|---|---|
| Steps | `rows` 的条数 | 227 / 223 / 217 / 228 / 223 |
| $\eta^{*}$ | `at_learning_rate` | 0.03878 / 0.02659 / 0.03878 / 0.01823 / 0.01823 |
| $\tilde{\ell}^{*}$ | `smallest_smoothed_loss` | 3.9787 / 4.1191 / 3.8501 / 3.6698 / 3.8279 |
| $\eta$ | `chosen_learning_rate`（= `choice.json` 的 `lr_range.<c>.chosen_learning_rate` = 训练的 `train_config.learning_rate`） | 3.878e-3 / 2.659e-3 / 3.878e-3 / 1.823e-3 / 1.823e-3 |
| （不成列）是否发散 | `diverged` | 五个都是 true，所以写进 caption 一句，不单列 |
| （不成列）最小值是否在最后一步 | `minimum_at_last_step` | 五个都是 false |

没有列出的 `at_step`（最小值所在的步，从 0 数）：196 / 189 / 196 / 182 / 182；它和 $\eta^{*}$ 一一对应，所以不进表。

## 正文要交代（caption 里不写）

- **范围测试**（Smith 2017 的学习率范围测试；做法和选择规则沿用 fastai 的 `lr_find`）：
  - 引用：`smith2017cyclical`（`docs/literature_review/related_work.bib`，arXiv 预印本；WACV 2017 的页码和 DOI 没核对到）。
  - 从模型的初始权重开始（种子 1337），在训练日的批上跑最多 300 步 AdamW；批的取法、weight decay 0.01 和梯度裁剪 1.0 与正式训练相同，
    没有 warm-up，也没有学习率计划。
  - 第 $k$ 步（$k = 0, \dots, 299$）的学习率 $\eta_k = 10^{-6} \cdot (10 / 10^{-6})^{k/299}$，即从 $10^{-6}$ 指数增长到 10。
    上端取 10（fastai 的值）是因为上端取 $10^{-2}$ 时，最后一步损失还在下降（prior D261）。
  - 每步记下学习率和这一批的训练损失（每个句子行上五列交叉熵之和，除以行数，与 validation 损失同一定义）。
  - 平滑：指数滑动平均，过去的权重 0.98，并做起始偏差修正：$a_k = 0.98\,a_{k-1} + 0.02\,\ell_k$，
    $\tilde{\ell}_k = a_k / (1 - 0.98^{k})$（这里 $k$ 从 1 数）。
  - 停止：某一步的损失不是有限数，或平滑损失超过此前最小平滑损失的 4 倍，就停（判为发散）。
  - 选择：平滑损失最小处的学习率 $\eta^{*}$ 除以 10，$\eta = \eta^{*}/10$。
  - 代码：`learning/ts_transformer/prior/train.py` 的 `learning_rate_range`、`smoothed`、`range_choice`、
    `RANGE_SMOOTHING`（0.98）、`RANGE_DIVISOR`（10）；正式训练的学习率计划 `learning_rate_factor`。
- **正式训练用 $\eta$ 作峰值**：500 步线性 warm-up 升到 $\eta$，然后按余弦降到 0（第 120 轮的最后一步）；每种配置 120 轮全部训练，
  保留 validation 损失最小那一轮。其余设置见 `size_holdout.md`。
- **五个测试都发散了，而且最小值都不在最后一步**，所以每个选择都由损失曲线决定，而不是由测试的上端或停止的位置决定。
  五个测试都是被“超过最小值 4 倍”这一条停下的，没有一个出现非有限的损失。

## 读法和注意

- **大的模型要小的学习率。** A、C 选 3.88e-3，B 选 2.66e-3，D、E 选 1.82e-3。更深（D）或更宽（E）时，范围测试的最低点左移。
  B（只有 2 层）比 A、C 低，这一点不随大小单调。
- **图 (a) 只看得到三条虚线**：A 和 C 的 $\eta$ 相同（重合），D 和 E 的 $\eta$ 相同（重合）。
- **平滑损失的最小值（约 4）高于当时的原始损失**：平滑有滞后。例如 A 在最小值那一步（第 196 步）的原始损失是 2.04，平滑后是 3.98。
  这不影响选择规则，规则就是按平滑曲线定的。
- **图 (b) 和尺寸表一致**：C、D、E 在第 74、48、45 轮最好，之后损失回升；A、B 一直降到最后几轮。
- 图上 (b) 的轴标签和标题写 “validation loss”（论文里 select 日叫 validation；2026-11-01 改了脚本并重画）。
- **学习率的选择会浮动约 ±0.1 个数量级**（GPU 计算不是逐位确定的）：据中文读数，A 在正式运行前的检查运行里选了 3.0e-3。
  检查运行的文件不在运行目录里，这个数本文没有核对。
