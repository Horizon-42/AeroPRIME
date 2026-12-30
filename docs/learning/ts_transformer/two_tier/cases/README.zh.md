# 案例库

值得单独看的航迹，每个案例能原样重飞，并导出到前端 Training 视图（每个案例一个集合，集合名 `case_<id>`）。

- **清单**：`cases.json`（`ts-case-library-v1`）。字段见导出脚本 `learning/ts_transformer/experiments/case_export.py` 的说明。
  `title` 和 `why` 用英文写，前端会显示。
- **加一个案例**：在 `cases` 里加一条，提交，然后运行
  `./py learning/run_ts.py case_export`。只导出还没有集合的案例（增量），已导出的跳过。
- **随机数**：
  - `"from": "train"`：第 r 轮训练抽的第 p 个窗口、第 d 遍。注意第 r 轮的训练由第 r − 1 轮的模型来说，所以 `model` 写 r − 1。
  - `"from": "select"`：select 读数的第 p 个窗口、第 d 遍（d 从 0 数）。第 0 遍就是每轮的 select 读数，1、2、3 遍是多遍读数。
    只能是温度 1、用 campaign 自己执行器的读数；用别的温度或执行器读到的案例不能写进来。
  - `model` 一般是案例当时的模型；写别的轮次就是有意换模型重飞（`masks` 同理）。
- **代码**：用导出时的代码重飞，集合里记录导出的提交。
- **`elsewhere`**：以前用别的方式发布过的案例，只登记，不在这里重飞。

## 现有案例

| id | 说明 |
|---|---|
| `terrain_r11_kmsy_ground_contact` | 地形 campaign 第 11 轮，多遍读数 draw 1：进近区内低于下滑道下降到入口标高（规则 17 的由来） |
| `terrain_r11_kstl_ground_contact` | 同上，KSTL，draw 2，整段在障碍物净空面下面 |
| `ocs_r10_kstl_first_row_under_terrain` | ocs campaign 第 10 轮训练：B 类起点下移 291 m，第一行离机场标高 86 m，四面地形下限都更高；修复前 campaign 因“没有可选词”中断 |
| `d325_r47_krdu_dal1279_departure_dependent` | D325 第 47 轮训练，KRDU 8 次全和同一架起飞飞机失去间隔（组内无信号）：05L 进场对 05R 起飞，相关平行跑道的起飞对进场规则，每次都在第 63 步 |
| `d325_r47_krdu_dal2783_departure_same_runway` | 同上：23R 同一跑道起飞对进场，第 65 步 |
| `d325_r47_krdu_aal1759_departure_crossing_14` | 同上：交叉跑道 14 的起飞，雷达 / 竖向间隔；判定只让起飞飞机负责，`--recorded-losses commanded` 照样记在进场飞机上 |
| `d325_r47_krdu_mxy745_departure_23l_airborne` | 同上：23L 离场后的起飞飞机，雷达 / 竖向间隔，差 270 m |
| `d325_r47_krdu_sgx221_departure_late` | 同上：05R 起飞，失去间隔很晚（第 139–144 步） |
| `qualitative_d308_r9`（elsewhere） | 11-15 的 D308 第 9 轮定性案例 27 组，在 Evaluate 视图 |
