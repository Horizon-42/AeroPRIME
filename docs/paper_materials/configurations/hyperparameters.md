# Hyperparameters of the two-tier model

本文档按模型的双层架构，列出论文需要报告的超参数和重要规定。

- 上层（language tier）：Stage B 的 prior（先验语言模型），Stage C / D 的 post-training（GRPO 后训练）。
- 下层（execution tier）：Stage A 的 vocabulary 和 executor（自动驾驶执行器）。只列重要的假设和规定。

写法约定：

- 名字用英文，正文用中文。
- 代码路径相对于 `learning/ts_transformer/`。行号是 2026-10-31 `two-tier-learn` 分支上的行号。
- "Design" 列指 `docs/learning/ts_transformer/two_tier/design/` 下的设计文档和决定编号（D 编号）。
- 运行目录相对于 `4dTrajectory/outputs/POOLED/`，实际文件在 工作站 上。

---

## 0 Which models these values describe

先验和后训练都有过几代。本文档描述当前设计线：

| Stage | Model | Directory | Note |
|---|---|---|---|
| A | Vocabulary + executor | `instruction_language/v19_20261014`, `executor/v24_20261014` | Δ = 4 s |
| B | Prior base B22 | `prior/prior_holdout_b2_20261101/A/s1337` | Configuration A，标注 v24（`prior/size_holdout.md`，D261）。阶段 C、D 两行仍是从旧 base B21（Configuration C）出发的运行 |
| C | GRPO `spread`, 24 rounds | `post/post_grpo_spread_r24_20261018` | Round 19 是阶段 C 最好的一轮，也是阶段 D 的起点 |
| D | GRPO `spread` + conflict credit | `multi/multi_d234_conflict_credit_20261019`（D235）→ `multi_d241_v2_from_d235_20261022` → `multi_d252_k4_w2000_from_d241_20261026` → `multi_d255_nodata_from_d252_20261028` | 阶段 D 还在进行；D235 第 46 轮做过一次 val 读数 |

注意：`results/two_tier_results.md`（2026-10-12）报告的是更早一代：B5 的 base、分支法（branch）的 C-r5 和 D-r7。那一代的数值与本文不同。论文如果用新结果，就用本文的数值。

方法的选择：阶段 C 和 D 的方法都是 GRPO `spread`（multi_control.md D210、D221）。

---

## 1 Upper tier — Stage B: the prior

先验是一个因果 Transformer 语言模型。每一行（Δ = 4 s）说五列词：runway、heading、altitude、angle、speed。

### 1.1 Architecture (Configuration A)

| Name | Value | Code | Design |
|---|---|---|---|
| `d_model` | 128 | `campaign/prior_choice.py:35` `CONFIGURATIONS`（`PriorConfig` 的默认值仍是 C 的 192） | D261 |
| `layers` | 4 | 同上 | D261 |
| `heads` | 4（每头宽 32） | 同上 | D261 |
| `feedforward` | 512（= 4 × `d_model`） | 同上 | D261 |
| `dropout` | 0.1 | `prior/model.py:93` | D40 |
| `rope_base` | 10,000（RoPE 用行的时间，单位秒） | `prior/model.py:64` `ROPE_BASE` | D16, D65 |
| Positional embedding | 无行位置嵌入，无 "time from row 0" 输入；时间只经 RoPE 进入 | `prior/model.py:120` `rope_angles` | D16 |
| Candidate pool | 候选跑道 token 经一次注意力汇入行，权重和为 1 | `prior/model.py:456` `CandidatePool` | D65 |
| Parameters | 985,005 | `prior/prior_holdout_b2_20261101/A/s1337/config.json` `parameters` | `prior/size_holdout.md` |
| Variant | `full`：候选向量 6 个特征，无跑道常数 | `prior/batch.py:47` `CANDIDATE_FEATURES` | D39, D206 |

当前选择（标注 v24，每种配置用自己的学习率，同一次留出，D261）：A 的 validation 损失 1.0255，B 1.0492，C 1.0618，E 1.1004，D 1.1189；种子尺度 0.0024，只有 A 在最好分数的两倍种子尺度以内，选 A。数值和解读见 `prior/size_holdout.md`。

下表是旧的规模比较（标注 v19，同样的训练值，五折留一机场交叉验证，prior.md §5），当时选了 C，现在只作证据：

| Configuration | `d_model` | Layers | Heads | FF | Parameters | Mean held-out loss |
|---|---|---|---|---|---|---|
| A | 128 | 4 | 4 | 512 | 985,005 | 1.4091 |
| B | 192 | 2 | 6 | 768 | 1,275,821 | 1.4159 |
| **C** | 192 | 4 | 6 | 768 | 2,165,549 | **1.4067** |
| D | 192 | 8 | 6 | 768 | 3,945,005 | 1.4378 |
| E | 256 | 4 | 8 | 1,024 | 3,804,845 | 1.4338 |

配置列表在代码中：`campaign/prior_choice.py:35` `CONFIGURATIONS`。选择规则（D40）：分数在最好分数的两倍种子尺度（0.042）以内的配置中，选参数最少的；选择只在 C 和 E 之间做，结果是 C。数值和解读见 `ablation/prior_cv.md`。

### 1.2 Input scales

所有输入都用固定的物理尺度，不用训练数据的统计量（D41）。

| Input | Scale | Code | Design |
|---|---|---|---|
| Distance before a threshold | asinh(d / 1 km) | `prior/inputs.py:32` `DISTANCE_SCALE_M` | D65 |
| Offset right of a final; height above the glidepath | asinh(d / 100 m) | `prior/inputs.py:36` `PATH_OFFSET_SCALE_M` | D13, D204 |
| Heights | / 1 km | `prior/inputs.py:33` `HEIGHT_SCALE_M` | D58 |
| Ground speed | / 100 m/s | `prior/inputs.py:37` `SPEED_SCALE_MPS` | D65 |
| Vertical rate | / 10 m/s | `prior/inputs.py:38` `VERTICAL_RATE_SCALE_MPS` | D65 |
| Time since a word | log(1 + t / 2 s) / 5 | `prior/inputs.py:140` `Heard` | D17 |
| Motion inputs | 行前 2 s 的位移；第 0 行为 0，且 `no_motion` = 1 | `prior/inputs.py:59` `motion` | D25, D60 |
| Observed rows before the first predicted step | 16 s（Δ = 4 s 时 4 行） | — | vocabulary §6 |

### 1.3 Training

| Name | Value | Code | Design |
|---|---|---|---|
| Optimizer | AdamW | `prior/train.py:172` `train` | prior.md §5 |
| `learning_rate` | 峰值 3.878 × 10⁻³（A 的学习率范围测试选出）；500 步线性 warm-up 后按余弦降到 0（第 120 轮末） | `experiments/prior_holdout.py`; `prior/train.py` | D261 |
| `warmup_steps` | 500 | `prior/train.py:38` | D40 |
| `weight_decay` | 0.01 | `prior/train.py:37` | D40 |
| `clip_norm` | 1.0（梯度范数裁剪） | `prior/train.py:39` | D40 |
| `tokens_per_batch` | 16,384 padded rows（按句长分组） | `prior/train.py:35` | D40 |
| `max_epochs` | 120，全部训练，保留 validation 损失最小那一轮的权重（A/s1337 是第 119 轮） | `experiments/prior_holdout.py` | D261 |
| `patience` | 不用（B22 训满 120 轮）；`prior/train.py:41` 的 15 是旧 base 的设置 | `prior/train.py:41` | D205, D261 |
| `seed` | 1337（种子尺度用 2024） | `prior/train.py:42`; `campaign/prior_choice.py:50` `SECOND_SEED` | prior.md §5 |
| Selection of sentences | `landed`：只学自身词飞行后能落地、且观测轨迹无故障的闭环句子 | `prior/selection.py:61` `kept` | D75, D111 |
| Data split | 按运行日：train / select / val / test = 53 / 9 / 14 / 14 天；test 封存 | `data/day_split_20260924.json`（repository root） | C32 |

### 1.4 Loss

| Name | Value | Code | Design |
|---|---|---|---|
| Teacher-forced NLL | 每个被问到的行，五列交叉熵之和；每一列的头读本行前面各列的真词 | `prior/train.py:72` `step_nll`, `:86` `batch_nll` | prior.md §5 |
| Normalisation | 除以被问到的行数（per-step loss） | `prior/train.py:86` | prior.md §5 |
| Column weights | 五列等权，无额外权重 | `prior/train.py:72` | prior.md §5 |

### 1.5 Speaking rules (inference)

| Name | Value | Code | Design |
|---|---|---|---|
| Temperature | 1（logits 除以温度后 softmax） | `prior/speaker.py:97` `draw` | D121 |
| Most go-arounds of a flight | 2；第二次后屏蔽 "go-around" | `prior/speaker.py:103` `MOST_GO_AROUNDS` | D68 |
| Procedure masks | `procedure-masks-v5` | `simulation/vocabulary/procedure.py:58` `PROCEDURE_MASKS` | D64 |
| Glidepath lower edge | 公布下滑道 − 60 m（FAF 内且在 LPV 锥内）；其余位置用 DA | `simulation/vocabulary/procedure.py:51` `GLIDEPATH_BELOW_M` | D64 |
| Random numbers | 每架飞机、每行、每列一个均匀数；`default_rng([seed, sample, index])` | `campaign/speaking_loop.py:75` `flight_numbers` | D96, D118 |

---

## 2 Upper tier — Stage C: single-aircraft post-training (GRPO)

一架被指挥的飞机在真实交通窗口中飞行。先验加上 traffic attention 模块，用 GRPO 训练。

### 2.1 Reward

| Name | Value | Code | Design |
|---|---|---|---|
| Reward | 落地且无间隔丢失：0.9ⁿ（n = go-around 次数）；否则 0 | `post/reward.py:21` `reward` | post_training.md D30 |
| `GO_AROUND_FACTOR` | 0.9 | `post/reward.py:15` | D30 |
| Loss of separation | 一个判官，IFR 原文读法（7110.65BB；不假设目视进近，2026-11-01） | `inference/separation.py` | C36 |
| Established on the final | G 为假，在 FAF 和 LPV 锥内，航迹与跑道航向差 ≤ 20° | `traffic_windows/established.py:33` `ESTABLISHED_MAX_ANGLE_DEG` | D92 |

### 2.2 GRPO group and advantage

| Name | Value | Code | Design |
|---|---|---|---|
| `method` | `grpo`：每个窗口从第一预测步说 K 次，K 句成一组 | `campaign/round_loop.py:71` `METHODS` | D221 |
| `continuations` (K) | 8 | `post/branches.py:76` `CONTINUATIONS` | D137, D221 |
| `group_weight` | `spread`：组内优势除以组内奖励的标准差 | `post/branches.py:84` `SPREAD`, `:209` `Group.spread` | D210, D221 |
| Advantage | 组内奖励减组均值 | `post/branches.py:183` `Group.advantages` | D221 |

### 2.3 Loss and loss weights

更新损失 = clipped surrogate + KL 拉回 base + teacher-forced 数据项（`post/loss.py:256` `update_step`）。

| Name | Value | Code | Design |
|---|---|---|---|
| `CLIP` (ε) | 0.2（逐词 ratio 裁剪） | `post/loss.py:83`; `:218` `surrogate` | post_training.md §2 item 5 |
| `KL_WEIGHT` (β) | 0.04（拉回 base 模型） | `post/loss.py:84`; `:227` `pull_to_base` | D115 |
| `DATA_WEIGHT` (λ) | 1.0（`landed` 句子的 teacher-forced NLL） | `post/loss.py:85`; `:247` `data_term` | D117 |
| Row weights | 每个被计入的行等权 | `post/loss.py:158` | D117 |
| Gradient clip | 无（`clip_norm` = None） | `campaign/round_loop.py` `Settings.clip_norm` | D168 |

### 2.4 Campaign settings（`post_grpo_spread_r24_20261018/campaign.json`）

| Name | Value | Code |
|---|---|---|
| `rounds` | 24 | `campaign/round_loop.py:84` `Settings` |
| `per_kind` | 每轮每种窗口 1,000：real、A、D、B | `Settings.per_kind` |
| `batch_windows` | 64 | `Settings.batch_windows` |
| `update_groups` | 4 组一次更新 | `Settings.update_groups` |
| `data_sentences` | 64 句数据项 | `Settings.data_sentences` |
| `prior_lr` | 1 × 10⁻⁵ | `Settings.prior_lr` |
| `traffic_lr` | 1 × 10⁻⁴ | `Settings.traffic_lr` |
| `weight_decay` | 0.01 | `Settings.weight_decay` |
| `epochs` | 1 pass / 轮 | `Settings.epochs` |
| `seed` / `select_seed` | 2028 / 1337 | `Settings.seed`, `Settings.select_seed` |
| `select_per_airport` | 200 个 select 窗口 / 机场 | `Settings.select_per_airport` |
| `start` | B21 base；traffic 模块输出初始为 0 | `campaign/round_loop.py:1072` `campaign_start`; D29 |

### 2.5 Traffic attention

| Name | Value | Code | Design |
|---|---|---|---|
| `traffic_hidden` | 64（token 网络隐宽） | `post/traffic_attention.py:55` `TrafficConfig` | D98 |
| `traffic_heads` | 4（注意力宽度 = `d_model`） | `post/traffic_attention.py:55` | D98 |
| Placement | 每层一个，加在 prior 每层旁边 | `post/traffic_attention.py:238` `add_traffic_attention`; `prior/model.py:643` | D96 |
| Token | 他机对本机的 edge features + 他机自身运动 | `post/edges.py:59` `TOKEN_FEATURES` | D117 |
| Horizontal scale | 5,556 m（3 NM，asinh） | `post/edges.py:62` `SCALE_M` | D117 |
| Height / speed / vertical rate | 1,000 m / 100 m/s / 10 m/s | `post/edges.py:63–65` | D117 |
| CPA horizon | 120 s | `post/edges.py:66` `CPA_HORIZON_S` | D117 |

### 2.6 Windows（训练场景）

| Kind | Rule | Code | Design |
|---|---|---|---|
| real | 真实交通 | `traffic_windows/scene.py:471` `real_windows` | D29 |
| A | 一架 3,600 s 以外落地的飞机移到本机落地 ±180 s 内（整 Δ，均匀） | `traffic_windows/scene.py:514` `inserted_window` | D103 |
| D | 前机在 [−120 s, +120 s] 内移动整 Δ，不为 0 | `traffic_windows/scene.py:536` `leader_moved_window` | D103 |
| B | 起点扰动：转向 ±15°，高度 ±300 m，速度 × (1 ± 0.1) | `traffic_windows/scene.py:604` `moved_start_window` | D123 |
| compressed | 他机相对时间 × c，c ∈ [0.8, 1) | `traffic_windows/scene.py:619` `compressed_window`; `experiments/post_windows.py:65` `COMPRESSED_C_MIN` | D231 |

阶段 C 正式 campaign 不用 compressed 窗口；阶段 D 用（§3）。

---

## 3 Upper tier — Stage D: multi-aircraft control (GRPO)

窗口内每架到达飞机都由模型指挥。值来自 工作站 上各 campaign 的 `campaign.json`；设置类在 `experiments/multi_train.py` 的 `Settings`（约 `:240–:350`）。

### 3.1 Credit and group

| Name | Value | Code | Design |
|---|---|---|---|
| `method` | `grpo`：每个窗口从起点说 K 次，每架被指挥飞机的 K 句为一组 | `experiments/multi_train.py:326` | D221 |
| `credit` | `conflict`：本机奖励 + 冲突伙伴在同一抽样中的奖励之和 | `multi/credit.py:88` `conflict_rewards`, `:70` `conflict_partners` | D234 |
| `group_weight` | `spread` | `post/branches.py:84` | D210 |
| `continuations` (K) | D235：8；D252 起：4 | `Settings.continuations` | D252 |

### 3.2 Loss weights

| Name | D235 | D252 | D255（当前） | Design |
|---|---|---|---|---|
| ε (`CLIP`) | 0.2 | 0.2 | 0.2 | `post/loss.py:83` |
| β (`KL_WEIGHT`) | 0.04 | 0.04 | 0.04 | `post/loss.py:84` |
| λ (`data_weight`) | 1.0 | 1.0 | **0.0** | `experiments/multi_train.py:277`; D253：λ = 0 无可见影响，D255 起不用数据项 |
| `dual_clip` (c) | 无 | 3.0 | 3.0 | `post/loss.py:191`（Ye et al. 2020）；D219 |
| `clip_norm` | 无 | 20.0 | 20.0 | `experiments/multi_train.py:316`；D219 |
| `epochs` | 1 | 2 | 2 | `experiments/multi_train.py:345`；D169 |

### 3.3 Campaign settings

| Name | D235 | D252 / D255 | Code |
|---|---|---|---|
| `per_kind` | 每种 200：real、A、D、B、compressed | 每种 400 | `Settings.per_kind` |
| `windows` | `d232` | `d232` | `experiments/multi_train.py:333`; D232 |
| `spans_s` | 300、600、1,200 s | 同左 | `Settings.spans_s` |
| `c_min` | 0.8 | 0.8 | `Settings.c_min`; D231 |
| `batch_rows` | 64、32、24（按 span） | 同左 | `Settings.batch_rows` |
| `prior_lr` / `traffic_lr` | 1 × 10⁻⁵ / 1 × 10⁻⁴ | 同左 | `Settings` |
| `weight_decay` | 0.01 | 0.01 | `Settings` |
| `update_groups` | 4 | 4 | `Settings` |
| `joint_heads` | 无 | 6（version 2 的 joint attention） | `multi/joint.py:39` `JointConfig`; D212 |
| `traffic_hidden` / `traffic_heads` | 沿用起点检查点（64 / 4） | 同左 | `post/traffic_attention.py:55` |
| `seed` / `select_seed` | 2038 / 2035 | 2040、2041 / 2035 | `Settings` |
| `select_per_airport` | 100 | 100 | `Settings` |
| `start` | C 的 `post_grpo_spread_r24_20261018` 第 19 轮 | D252：D241 第 23 轮；D255：D252 第 17 轮 | `Settings.start` |

---

## 4 Lower tier — Stage A: vocabulary and executor（重要假设与规定）

执行器把词飞成轨迹：3-DOF 质点模型、一阶执行器滞后、动态逆。它没有可训练参数。下面的值决定了"一个词飞出来是什么样"，所以属于模型的假设。完整表格见 vocabulary.md §8 和 `executor/point_mass_3dof.md`。

### 4.1 Time grid

| Name | Value | Code | Design |
|---|---|---|---|
| Row interval Δ | 4 s（消融 2、8 s） | — | vocabulary D11；`ablation/row_interval.md` |
| Executor cycle Δt | 1 s | `experiments/executor_spec.py:40` `CYCLE_S` | vocabulary §8 |
| Data rows | 2 s，UTC 偶数秒 | `data_pipe/labeller/measure.py:45` `step_s` | D25 |
| Start rule | `displacement-2s`：起始速度取行前 2 s 位移 | `simulation/executor/params.py:34` `START_RULES` | D77 |
| Leads L, L_γ, L_v | 各 4 s（词说出后 4 s 到达） | `data_pipe/labeller/measure.py:50` `heading_lead_s`; `simulation/executor/lateral.py:155`, `vertical.py:150`, `speed.py:95` | D229 |

### 4.2 Actuators and limits

| Name | Value | Code | Design |
|---|---|---|---|
| τ_T (thrust) | 1.5 s，**假设值，未从数据辨识** | `experiments/executor_spec.py:44` | 文献 1–3.5 s；验收须在 τ_φ = 1.0、2.0、3.5 s 下都通过 |
| τ_φ (bank) | 2.0 s，假设值 | `experiments/executor_spec.py:44` | 同上 |
| τ_n (load factor) | 0.8 s，假设值 | `experiments/executor_spec.py:44` | 同上 |
| Roll rate p | 15 °/s | `experiments/executor_spec.py:51` `ROLL_RATE_DEG_S` | D222 |
| Bank limit | min(arccos(cos γ / n_up), 45°) | `simulation/executor/inverse.py:25`（C++ `cpp/src/inverse.cpp:35`）；45° = `simulation/aerodynamic_model/actuators.py` `MAX_BANK_RAD` | 指令范围 |
| Load factor | 0.5 – 2.0 | `simulation/aerodynamic_model/actuators.py` `LOAD_FACTOR_BAND` | 指令范围 |
| Thrust fraction | −0.2 – 1.0（安装推力的比例；负值是有意的） | `simulation/aerodynamic_model/actuators.py` `MIN_THRUST_FRACTION`, `MAX_THRUST_FRACTION` | C4 |
| Lowest airspeed | 当前载荷因数下的失速速度，**无裕度** | `simulation/executor/speed.py:16`; `outputs/constraints/speed_floor.py` `stall_speed_mps` | D223 |

### 4.3 Words → targets

| Name | Value | Design |
|---|---|---|
| Heading grid | 5°，相对于在用跑道 R 的航向 | vocabulary D8 |
| Altitude reference | 机场标高 E 以上；层 T 飞在 T + E MSL | D58 |
| Level grid | 40 层：60 m 间隔到 1,260 m，120 m 间隔到 2,700 m，450 m 间隔到 5,400 m（E 以上） | D22, D59 |
| Descent classes | 名义 1.5 / 2.5 / 3.0 / 4.5°（边界 −0.5 / 2.0 / 2.75 / 3.75 / 10°） | D54, D56 |
| Climb angle | 1.25°（G 为假时） | D15, D28 |
| Go-around angle | 推力极限下的稳定爬升角，限于 1.885°–3°（AIM 5-4-21 b：200 ft/NM） | `simulation/executor/vertical.py:69–71` |
| Speed grid | 5 m/s，20–250 m/s | vocabulary §8 |
| "Unspecified" speed | 机型速度窗的中值（当前质量、载荷因数下的真空速） | §5.6 |

### 4.4 Judge and time limit

| Name | Value | Code | Design |
|---|---|---|---|
| Landing | evaluation 对进近穿越的判定：横向在半跑道宽内，高度在 LTP + TCH ± 22 m，速度在机型窗内 | `simulation/landing_judge.py:96` `LANDING_GATES`; `simulation/judge/metrics.py` `evaluate_record`（repository root） | D196 |
| Time limit | 剩余观测时间 × 1.5，每次 go-around 加 900 s | `experiments/executor_spec.py:46` `TIMEOUT_FACTOR`; `simulation/executor/executor.py:66` `GO_AROUND_EXTRA_S` | 用户 2026-10-02 |
| Crossing another runway | FAS 半宽 106.7 m（FAA Order 8260.58D Formula 3-1-1） | — | vocabulary §8 |
| Conformance bound | 参考轨迹 1e-6 m | `post/branches.py:80` `STATE_BOUND_M` | C33 |

### 4.5 What the executor deliberately does not do

- 不跟踪中心线，不看观测路径，不看未来的词（记忆：executor is a training tool；vocabulary §5.7, D9）。
- 不对失速速度加裕度（D223）。
- 时间常数不从数据辨识（vocabulary §8）。

---

## 5 Where to check a value

| What | Where |
|---|---|
| 先验的全部值 | `docs/learning/ts_transformer/two_tier/design/prior.md` §5、§9 |
| 阶段 C 的全部值 | `docs/learning/ts_transformer/two_tier/design/post_training.md` §5 |
| 阶段 D 的全部值和 campaign 历史 | `docs/learning/ts_transformer/two_tier/design/multi_control.md` §0.3、§8 |
| 执行器和词表的全部值 | `docs/learning/ts_transformer/two_tier/design/vocabulary.md` §8 |
| 一个 run 实际用的值 | 工作站 上 run 目录里的 `campaign.json`（`inputs.settings`）或 prior run 的 `config.json` |
| 损失公式（LaTeX） | `docs/paper_materials/architecture/training_objectives.tex` |
