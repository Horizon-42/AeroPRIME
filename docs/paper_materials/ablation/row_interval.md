# 指令句子行间隔 Δ 的消融（阶段 A）

状态：2026-10-25。LaTeX：`row_interval.tex`（表 `tab:ablation-row-interval`），分两部分：(a) train 日，(b) validation 日。

**名称。** 论文里的 validation 日就是项目的 select 划分（目录和 JSON 键名仍是 `select`）。项目另有封存的 val 划分，它不是论文里的 validation。

**caption 只写读表需要的**（表里是什么、每格是什么、符号）。做法和定义写进正文，见各节的“正文要交代”。

数字由 `scripts/row_interval_numbers.py` 从已封存的闭环句子读出，写在 `measured/row_interval_numbers.json`。
重新生成（`conda activate aeroviz` 之后；读约 2 GB 的数组，几秒 CPU，不飞任何东西）：

```bash
python docs/paper_materials/ablation/scripts/row_interval_numbers.py
```

## 意图

- 中：行间隔 Δ 决定指令多久说一次、执行器多久听一次、句子有多长。在训练任何模型之前，用标注器的闭环读数比较
  Δ = 2、4、8 s：看时间步粗到多少，句子仍能飞回观测航迹并落地。
- EN: The row interval Δ sets how often the words are said and heard and how long a sentence is. Before any model
  trains, the labeller's closed-loop reading compares Δ = 2, 4 and 8 s: how coarse a step still lets the sentences fly
  the observed paths and land.

| 行 | 内容 | 意图（中 / EN） |
|---|---|---|
| Δ = 2 s | 数据本身的行间隔，最细 | 中：上限：词说得最及时。EN: The upper bound: the words come as early as the data allows. |
| Δ = 4 s | 一半的行 | 中：句子减半，看是否仍然一样好。EN: Half the rows: is it still as good? |
| Δ = 8 s | 四分之一的行 | 中：再减半，看在哪里变差。EN: Half again: where does it break? |

## 共同的做法

- **同一套标注和执行器**：标注 `v19_20261014`，执行器 `v24_20261014`。三个 Δ 读的是同一次开环读法（2 s 行上的观测词）。
  - 只有 Δ 不同：观测词放到最近的 Δ 行上，闭环修正也只在 Δ 行上说（vocabulary §4.8、§4.9）。
- **闭环修正**：飞出的航迹离开参照超过容差时，标注器加一个修正词，向参照修回。
  - 参照是观测航迹；在五边上是跑道中心线和下滑道（D201、D203）。
  - 容差：横向 30 m、垂直 15 m；五边最后下降段横向 15 m、垂直 7.5 m（`spec.json` 的 `closed_loop_*`，D66）。
  - 修正词只有航向词和航迹角词；跑道、高度、速度三列不修正。
- **航班**：train 和 validation 日上所有标注成功、能飞的航班。
  - train 抽出 40,548 架，句子 40,526–40,528 句；validation 6,201 架，句子 6,199 句。
  - 没有句子的：没有机型动力学 3,267 / 542 架，没有识别出机型 488 / 84 架（train / validation），这些都不飞；闭环拒绝的 20–22 / 2 架。
- **每句的数**从首个预测步开始（句子开始后 16 s）算。

**正文要交代**（caption 里不写）
- 句子的结构：每 Δ 秒一行，一行说在这一行改变的词；第一行五列都说。
- 闭环修正和容差（横向 30 m、垂直 15 m，五边上 15 m、7.5 m），修正词只有航向和航迹角两列。
- 每句的数从句子开始后 16 s 算起；超出容差只数允许修正的行。
- 句子数：train 40,526–40,528 句，validation 6,199 句。

## 数据来源

在 `4dTrajectory/outputs/POOLED/instruction_language/v19_20261014/closed_loop/` 下：
- `summary.json` 的 `splits.<划分>.intervals.<Δ>`：
  - `outside_the_tolerance.<lateral|vertical>.share`：超出容差的行占比（只数允许修正的行）。
  - `last_row_lateral_m`：结束时横向偏差（中位、p95）。
  - `outcomes`：评估包的判定；表中落地率 = `landed` ÷ 句数。
  - `correction_words`：修正词总数（脚本核对它和数组相等）。
- `<划分>_<Δ>s.npz`：
  - `offsets`：每句的行数。
  - `words`：说出的词（不等于 −1 "不变" 的）。
  - `correction`：修正词标记。
  - `outcome`：每句的结果。
- 容差：`../spec.json`。

## 读法和注意

- **2 s 和 4 s 一样好，8 s 明显变差。**
  - 落地率：train 99.55 / 99.52 / 72.98 %，validation 99.23 / 99.23 / 72.96 %。
  - 与 `readouts/2026-10-14_glidepath_labels.zh.md` §3 的表相同。
- **4 s 的句子短得多**：行数是 2 s 的一半（三个 Δ 的行数 × Δ 都约 363 s，飞的时间相差不到一行）。
  - 说出的词少 42 %（119 → 70）。词数含第一行的五个词（第一行五列都说）；不算它们是 114 → 65。
  - 航向修正词 83 → 37。
- **8 s 不再变短**：行数再减半，但词数不再减少（70），修正词与 4 s 相当，角度修正反而更多（13.5 → 17.7）。
  - 我的读法：8 s 时每次修正来得晚，偏差变大，需要的修正并不少。
- **8 s 失败在横向**：
  - 结束时横向偏差 p95 是 37 m（2、4 s 是 13、15 m）。
  - 横向超出容差的行 46 %（2、4 s 是 13、18 %）。
  - 评估包的横向门是跑道宽度的一半，多数跑道是 22.86 m；8 s 的 p95 超过了它。
  - 评估包判不合格的主要是横向门：`readouts/2026-10-12_landing_verdict_labels.zh.md` §1、§6（标注 v15 的回放样本），以及
    `2026-10-14_glidepath_labels.zh.md` §3（v19："Δ = 8 s 仍然受横向限制"）。
- **Δ = 4 s 是用户的选择**（2026-10-04，vocabulary D11）。
  - 当时依据的是 A25 的读数：`readouts/2026-10-04_stage_a_a25_report.zh.md`，标注 `v10_20261004`，旧的降落判定。
  - 那时 8 s 还落地 96.7 %（validation）。
  - 2026-10-12 起降落改为评估包对进近穿越的判定。那天的第一版标注 v13 上，三个 Δ 还差不多（validation 2 / 4 / 8 s：
    84.7 / 83.0 / 82.1 %）。
  - 之后五边上的容差减半（v14，D66），修正改为读前方的误差（v15，D197）：2、4 s 升上去，8 s 降到约 70 %
    （`2026-10-12_landing_verdict_labels.zh.md` §1、§2.1）。现在的 v19 是 99.2 / 99.2 / 73.0 %。
  - 我的读法：五边容差收紧以后，修正必须说得及时，8 s 一行太慢。
  - 本表是现在的标注和判定；它和当时的选择方向一致：2 s 和 4 s 一样好，4 s 的句子短一半。
- **封存的 val 划分不在表里**（它不是论文的 validation）：闭环 summary 不显示 val 的读数（D85）。上面那份 2026-10-14 的 readout 列了 val 的落地率：99.50 / 99.48 / 73.88 %。
- **表里没放的读数**（都在 `measured/row_interval_numbers.json`，train）：
  - 不允许修正的行上留下的误差：
    - 横向到 p99 都是 0 m。
    - 垂直 p50 / p90：28 / 103、28 / 101、29 / 101 m。三个 Δ 相同：这些是平飞保持和爬升，不修正，与 Δ 无关。
  - 每句最大横向偏差 p50：52、58、73 m。
  - 观测航向词说出的早晚（负数是早），均值 −0.02、−0.29、−1.38 s；p5–p95：
    - 2 s：−0.9 到 +0.9 s
    - 4 s：−1.9 到 +1.8 s
    - 8 s：−3.8 到 +2.8 s
