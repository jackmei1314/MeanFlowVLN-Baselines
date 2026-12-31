# traj_new 数据集 + MeanflowVLN 指标适配（SatNav 扩展）

本目录把 [MeanflowVLN](../MeanflowVLN) 使用的 RemoteUAV `traj_new` 数据集、观测方式、
动作空间与评价指标（内接圆 Success@0.6 / SPL / SR / GP）接到 SatNav 上，**同时保留 SatNav
原有的全部逻辑**（`VLNTask`、`SatSim`、数据集、训练器、评测器默认行为一行未改）。

设计原则：

1. **只加不改**。SatNav 核心仅有一处向后兼容扩展：`satnav/core/env.py` 支持可选的
   `TASK.CLASS`（缺省仍为 `VLNTask`），用于把 `TrajNewTask` 注入 `Env`。
2. **仿真器走官方扩展点**。`SIMULATOR.CLASS: trajnew.simulator.TrajNewSimulator` 由
   `satnav.sims.create_simulator` 动态加载，不需要改 `satnav/sims`。
3. **指标只有一份实现**。`trajnew/measures.py::evaluate_path` 是 MeanflowVLN
   `SimulatorBatchMap._eval_item` 的逐行移植，`TrajNewTask` 与各 `Measure` 都是它的薄包装，
   黄金样例（`tests/fixtures/reference_cases.json`）由 MeanflowVLN 官方代码生成并逐项比对。
4. **逐像素可复现**。地图观测沿用 MeanflowVLN `_get_obs` 的
   `cv2.getPerspectiveTransform` + `cv2.warpPerspective`、同样的 `dst` 顺序与原始分辨率地图，
   测试里与内联参考实现做 `np.array_equal` 断言。

---

## 1. 快速开始

```bash
conda activate Detectron2
cd /media/my123/7A147FE4147FA1B5/LinuxFIles/RemoteVLN_tasks/SatNav

# 单卡（GPU1）评测：goal-follower 策略，val_unseen 前 50 条
CUDA_VISIBLE_DEVICES=1 python trajnew/scripts/evaluate.py --split val_unseen --limit 50

# 汇总报告（MeanflowVLN 风格一行 + 每 episode 表）
python trajnew/scripts/report.py --results-root data/results/trajnew --split val_unseen

# 全量 val_unseen / val_seen / train
CUDA_VISIBLE_DEVICES=1 python trajnew/scripts/evaluate.py --split val_unseen
```

输出（`data/results/trajnew/<split>/`）：

```
rank_00000/episodes.jsonl   # 每条 episode 完整记录（含 metrics / action_trace）
rank_00000/done.json
summary.json                # aggregate_run 的均值指标
```

`--resume` 复用已完成 episode；不加则遇到已有结果会以退出码 2 提示（`ResumeRequiredError`）。
`--max-steps N` 会同时改写 `ENVIRONMENT.MAX_EPISODE_STEPS`（`Env` 自身也会截断 episode，
只设置 `EvaluationConfig.max_steps` 只能缩短、不能延长）。

### 实测（goal-follower 策略，`CUDA_VISIBLE_DEVICES=1`，RTX 4090 D）

goal-follower 是"已知目标点"的确定性策略（与 SatNav 自带 `greedy` oracle 基线同类），
用途是验证数据集、仿真器与指标的链路是否正确，**不代表任何学习方法的能力**：

| 配置 | episodes | SR | OSR | SPL | GP (m) | IoU | 平均到目标距离 (m) | 轨迹长 (m) |
|---|---|---|---|---|---|---|---|---|
| val_unseen, 连续动作, 15 步 | 937（全量） | **100.00 %** | 100.00 % | **99.93 %** | 330.12 | 0.8414 | 6.49 | 330.66 |
| val_seen, 连续动作, 15 步 | 100 | **100.00 %** | 100.00 % | **99.94 %** | 317.17 | 0.8172 | 6.40 | 317.93 |
| val_unseen, 离散动作, 90 步 | 20 | 75.00 % | 75.00 % | 75.00 % | 286.01 | 0.5853 | 20.70 | 288.00 |
| val_unseen, 离散动作, 15 步 | 60 | 0.00 % | 0.00 % | 0.00 % | 63.43 | 0.0145 | 268.46 | 63.67 |

连续动作能到 100 % 说明"数据加载 → 图像 warp 渲染 → 动作几何 → 内接圆指标"整条链路是对的：
0.6 阈值下双向中心包含也满足，SPL 与 GP 与 GT 路径长度（336.60 m）几乎相等（GP 330.12 m，差 6.5 m）。

> 早期版本只有 94 %：goal-follower 一步就把高度拉到目标尺寸（如 106 m → 220 m），
> 而 MeanflowVLN 的 `move_view_corners` 在 zoom 越界时会整步回滚，于是 agent 15 步原地不动。
> 现改为**按进度插值高度**（`alpha = 1 - d_t/ d_0`，对齐 MeanflowVLN teacher 的做法）并加
> 停滞回退（检测到没动就取消 zoom、必要时轻微转向/后退），失败数 56 → 0。

最后两行不是 bug：离散动作每步 10 m，15 步最多约 143 m，而 val_unseen 的 `gt_net_length`
均值 336.6 m，预算不足所以必然失败——说明 `MAX_EPISODE_STEPS`（MeanflowVLN 的
`max_action_len=15`）只与**连续动作**空间搭配才有意义；离散模式把 `--max-steps` 调到 90 才能跑完整路径
（高度按 50 m 递增，会额外消耗动作预算，故 90 步下为 75 %）。

### GT 教师强制自检（`--policy gt`）

为了单独验证"指标逻辑"（而不是策略能力），再加一个 oracle：每一步直接把 `gt_path_corners[t]`
通过 `simulator.set_corners()` 装进状态，最后一步 STOP。此时指标有解析解：

| 指标 | 期望 | val_seen | val_unseen | t_unseen |
|---|---|---|---|---|
| SR / OSR | 100 % | **100.00 %** | **100.00 %** | **100.00 %** |
| IoU | 1.0 | **1.0000** | **1.0000** | **1.0000** |
| SPL | mean(gt_net / gt_len) | 99.7199 % | 99.7441 % | 99.7413 % |
| GP | mean(gt_net) | 335.9906 m | 336.6007 m | 349.3901 m |
| 到目标距离 | 0 | 0.0000 m | 0.0000 m | 0.0000 m |
| 轨迹长 | gt_len | 337.0055 m | 337.5147 m | 350.3793 m |

```bash
CUDA_VISIBLE_DEVICES=1 python trajnew/scripts/evaluate.py --split val_unseen --policy gt \
    --max-steps 15 --output-dir data/results/trajnew/gt_oracle_val_unseen
```

三列与"纯解析"版本（直接对 `gt_path_corners` 调 `evaluate_path`）**逐位相同**：
val_unseen 解析值 SR 100 / SPL 0.997441 / GP 336.600744，rollout 值完全一致。
SPL 不到 100 % 是定义使然（GT 折线比首尾直线长 0.26 %），不是缺陷。

步数预算对这一项**不敏感**：GT 四边形数在 val_unseen 为 2–9（中位 5，train 最多 10），
所有 episode 都在 ≤9 步内自行 STOP，没有一条被截断。实测 `--max-steps` 取 8 / 15 / 30，
val_unseen 结果完全相同（SR 100 %、SPL 99.7441 %、GP 336.6007 m、IoU 1.0000）。

> 实现要点：GT 策略不能用 `{"forward":0,"right":0,"altitude":ratio}` 当 no-op ——
> MeanflowVLN 的高度通道编码是 `round(ratio*640)+10`（整数米），会把足迹重新缩放
> 0.1–0.5 m，IoU 掉到 0.9939。为此给 `TrajNewSimulator` 加了一个显式 no-op
> `{"hold": True}`（不改状态、不置 `is_stop_called`），GT 策略用它保证逐位一致。

### 离散教师上限（`--policy teacher`）

`--policy gt` 证明"指标逻辑对"，但它每步是一个 100–270 m 的瞬移，**不是 SwiftVLN 能执行的动作**。
`--policy teacher`（`trajnew/policies/teacher_follower.py`）回答另一个问题：

> 只允许 SwiftVLN 的四个离散动作（前进 10 m / 左转 15° / 右转 15° / STOP），
> 用渲染训练数据时那套贪心 GT 航点规划器真的驱动模拟器，指标能到多少？

它是"GT 动作回放"的上限（oracle 读 `aux_info["gt_path_corners"]`，与
`SwiftVLN/output/make_trajnew_dataset.py::build_episode` 的规划器逐步一致，只是走 `Env.step` 而不是离线预渲染）。

val_unseen 937 条全量（`--max-steps 200`，224 px，纯 CPU，约 6 分钟）：

| 指标 | 值 |
|---|---|
| SR / OSR | **46.53 %** / 46.53 % |
| SPL | 46.09 % |
| GP / OGP | 332.53 m / 332.53 m |
| IoU | 0.5745 |
| 到目标距离 | 4.07 m |
| 轨迹长 / GT 长 | 337.95 m / 337.51 m |

步数分布：min 5 / p10 34 / p25 43 / **中位 55 / 均值 57.85** / p75 70 / p90 86 / max 200；
937 条里 934 条由策略自行 STOP，只有 3 条撞到 200 步上限（规划器在贴边处震荡）。

**为什么只有 46.5 %：动作空间缺"高度/缩放"通道。** 501 条失败里有 490 条（97.8 %）
离目标中心 ≤5 m —— 位置已经飞到了，但足迹边长从起飞高度起就被冻结，
而 GT 四边形边长沿航线大幅变化（初始高度 → 目标高度）。逐条核对：把"同心正方形、边长比"
的理论上限 `(min(e0,e_goal)/max(e0,e_goal))²` 与实际 IoU 对比，均值 0.386 vs 0.381（差 −0.004），
99.2 % 的失败 episode 达到理论上限的 90 % 以上。也就是说 IoU 完全由**尺寸比**解释，
不是路径或指标问题。

结论：在"4 离散动作 + 内接圆 IoU≥0.6"这套组合下，**连 GT 动作的上限也只有 46.5 %**，
瓶颈是动作空间没有"改变足迹大小"的通道。

### 七动作上限（`--policy teacher7`）

按"4 个原动作 + 前进 50 m + 上升 10 m + 下降 10 m"扩展后的动作空间
（`SIMULATOR.FORWARD_STEP_SIZE_LARGE=50`、`SIMULATOR.ALTITUDE_STEP_SMALL=10`，
动作名 `MOVE_FORWARD_LARGE` / `MOVE_ALTITUDE_UP_SMALL` / `MOVE_ALTITUDE_DOWN_SMALL`），
同一套 GT 航点规划器（oracle）的结果，val_unseen 937 条全量：

| 动作空间 | SR | OSR | SPL | GP | IoU | 步数 min / mean / max |
|---|---|---|---|---|---|---|
| 4 动作（10 m / 15°） | 46.53 % | 46.53 % | 46.09 % | 332.53 m | 0.5745 | 5 / 57.85 / 200 |
| **7 动作（+50 m、±10 m 高度）** | **99.25 %** | **99.25 %** | **98.15 %** | 331.30 m | **0.9482** | **6 / 43.42 / 300** |
| GT 瞬移（`--policy gt`） | 100.00 % | 100.00 % | 99.74 % | 336.60 m | 1.0000 | 2–9（均值 5.18） |

- 加了高度通道后，足迹边长可以在航线中跟随 GT 缩放，失败从 501 条降到 **7 条**；
  50 m 大步长把平均步数从 57.85 压到 43.42。
- 剩余 7 条（`1217:2_2:532`、`1357:0_3:130`、`1357:1_3:367`、`1431:3_1:893`、
  `1462:2_4:652`、`1472:3_0:929`、`2009:0_16:221`）全部是**数据/边界问题**：
  起始足迹的边到地图 bbox 的余量只有 3–65 m（远小于半边长），即有角点已经贴边/出界，
  而 MeanflowVLN 的边界判据是"任一阶段出界就整步作废"，任何缩放/转向都被拒绝。
  这些 episode 在 MeanflowVLN 原版里同样无法执行，属于数据治理问题而不是动作空间上限。

实现要点（`trajnew/policies/teacher_follower.py::SevenActionTeacherFollowerPolicy`）：
每步先用 `geometry.move_view_corners` 对候选动作做"可行性探测"（不改状态），
再提交真正可行的动作；若目标高度被 bbox 拒绝，则短暂冷却（3 步）并改用前进/转向
把足迹从贴边位置挪开，而不是永久放弃高度控制。

LoRA 微调：

```bash
CUDA_VISIBLE_DEVICES=1 python trajnew/train.py --smoke                  # 40 步快速验证（真实 Seq2Seq + LoRA）
CUDA_VISIBLE_DEVICES=1 python trajnew/train.py --dataset --split train  # 在 traj_new 上训练
CUDA_VISIBLE_DEVICES=1 python run.py --exp-config configs/trajnew_lora_train.yaml --run-type train
```

测试（全部离线、CPU）：

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest trajnew/tests -q
```

---

## 2. 数据与几何：与 MeanflowVLN 的对应关系

| 项目 | MeanflowVLN | 本适配 |
|---|---|---|
| 标注 | `annotations/traj_new/{split}_data.json`（JSON 列表） | 同文件；`TrajNewDataset` 逐条转 `VLNEpisode` |
| 轨迹表示 | `gt_path_corners`: 每步一个 `4×[lat, lon]` 四边形 | 原样存入 `episode.aux_info["gt_path_corners"]`（**不重建**，因为四角并非正方形） |
| 起点 | 第 0 步四角中心 + 该四角导出的朝向 | `start_position=[lon,lat,alt_m]`，`start_rotation=heading(corners[0])` |
| 终点 | 最后一步四角 | `goals=[NavigationGoal(position=四角中心)]` |
| 高度 | 由四角边长换算：`edge_deg * 11.13e4` | 同（注意 `des_altitude` 是**终点**高度，不是起点） |
| 地图 | `train_images/<map_name>.tif`，`cv2.imread(path, 1)` | 同；LRU 缓存（`MAP_CACHE_SIZE`）控制内存 |
| 观测 | `_get_obs`：`gps_to_img_coords` → `getPerspectiveTransform(img_corners, dst)` → `warpPerspective` | `geometry.render_corners`，`dst=[[0,0],[W-1,0],[W-1,H-1],[0,H-1]]`，与参考实现逐像素一致 |
| 像素映射 | `x=round((lon-bl_lon)/lat_ratio)`，`y=round((tr_lat-lat)/lat_ratio)` | 同（`lng_ratio` 与 `lat_ratio` 相等，统一用后者） |

单位常量：`M_PER_DEG = 11.13e4`（`trajnew/geometry.py`）。

### 动作空间

连续动作沿用 MeanflowVLN 语义，但支持**具名 dict**（推荐）：

```python
{"forward": f, "right": r, "altitude": a}   # f, r ∈ [-1,1]，a ∈ [0,1] 为高度比例
{"stop": True}                              # 仅在 REQUIRE_STOP=true 时影响成功判定
```

解码（等价于 `MeanflowVLN/agent.py:914-927`，其网络输出按 `[right, forward, altitude]` 排列）：

```
theta_deg    = degrees(atan2(right, forward)) % 360     # 相对当前朝向的顺时针转角
distance_deg = hypot(forward, right) * 0.5 * |c0 - c1|
target_alt_m = 10 + 640 * altitude
```

之后统一走 `move_view_corners(corners, theta, distance_deg, target_alt_m, ...)`：
**缩放 → 旋转 → 前进**，每阶段越界即回退该阶段（与参考实现一致；旋转被拒时朝向保持旧值）。
离散动作（`MOVE_FORWARD` / `TURN_LEFT` / `TURN_RIGHT` / `MOVE_ALTITUDE_UP` / `MOVE_ALTITUDE_DOWN`）
走同一几何路径，因此两种动作空间可以混用。

---

## 3. 评价指标（MeanflowVLN 完全一致）

设最后一步预测四角为 `P_T`，GT 最后一步四角为 `G_T`：

| 指标 | 定义 |
|---|---|
| `iou` | `compute_inscribed_circle_iou(P_T, G_T)`：两四边形**最大内接圆**的 IoU（旋转不敏感） |
| `success` | `iou >= TASK.IOU_THRESHOLD (0.6)` **且** 双向中心包含：`G_T` 包含 `mean(P_T)` 且 `P_T` 包含 `mean(G_T)`；`TASK.REQUIRE_STOP=true` 时还要求 STOP |
| `oracle_success` | 轨迹中任一步 `iou >= 0.6`（MeanflowVLN 原实现无包含检查，此处保持一致） |
| `spl` | `success * gt_net_length / max(trajectory_lengths, gt_net_length, 0.01)` |
| `gp` | `gt_net_length - ||mean(P_T) - mean(G_T)|| * M_PER_DEG`（可正可负，过冲为负） |
| `oracle_gp` | `gt_net_length - min_t ||mean(P_t) - mean(G_T)|| * M_PER_DEG` |
| `sr` / `oracle_sr` / `spl_percent` | 上述指标 ×100（汇总时按 episode 求均值） |
| `trajectory_lengths` | `Σ||mean(P_t) - mean(P_{t-1})|| * M_PER_DEG` |
| `gt_net_length` | `||mean(G_0) - mean(G_T)|| * M_PER_DEG`（等值于 `des_distance`，可做一致性检查） |
| `gt_length` | GT 逐步路径长度 |

`TrajNewTask.get_metrics()` 固定返回 13 个键：
`distance_to_goal, iou, success, sr, oracle_success, oracle_sr, spl, spl_percent, gp, oracle_gp,
path_length, gt_length, gt_net_length`。

> 阈值 0.6、最大步数 15、`REQUIRE_STOP=false` 默认与 MeanflowVLN 训练/评测设置一致
> （`--iou_thresheld 0.6 --max_action_len 15`）。

---

## 4. 配置

`trajnew/configs/traj_new_eval.yaml` 关键项：

```yaml
ENVIRONMENT:
  MAX_EPISODE_STEPS: 15          # = MeanflowVLN max_action_len
SIMULATOR:
  TYPE: trajnew
  CLASS: trajnew.simulator.TrajNewSimulator
  VIEW_SIZE: 224                 # 观测边长（与 SatNav RGB_SENSOR 一致）
  FORWARD_STEP_SIZE: 10          # 离散前进，米
  TURN_ANGLE: 15                 # 离散转向，度
  MIN_ALTITUDE: 10               # MeanflowVLN 高度动作范围 [10, 650]
  MAX_ALTITUDE: 650
  ALTITUDE_STEP: 50
  MAP_CACHE_SIZE: 4              # 解码后的地图 LRU（3000×5000 tif ≈ 45 MB）
TASK:
  CLASS: trajnew.task.TrajNewTask
  IOU_THRESHOLD: 0.6
  REQUIRE_STOP: false
  MEASUREMENTS: [IOU, DISTANCE_TO_GOAL, SUCCESS, SR, ORACLE_SUCCESS, ORACLE_SR,
                 SPL, SPL_PERCENT, GP, ORACLE_GP, PATH_LENGTH, GT_LENGTH, GT_NET_LENGTH]
DATASET:
  TYPE: TrajNew
  SPLIT: val_unseen
  ANNO_DIR:  /home/my123/Documents/RemoteUAV/datasets/annotations/traj_new
  SCENES_DIR: /home/my123/Documents/RemoteUAV/datasets/train_images
  LIMIT: null                    # <=0 / null 表示全量
```

`TASK.CLASS` 与 `DATASET.CLASS` 是 `satnav/core/env.py` 新增的**唯一**核心扩展（两者都缺省回到
原始实现，原始 SatNav 行为不变）：

```python
dataset_class = Env._resolve_dataset_class(dataset_config)   # 缺省 SatNavDataset
task_class    = Env._resolve_task_class(task_config)         # 缺省 VLNTask
self._task    = task_class(task_config, self._sim)
```

### 步数预算（`MAX_EPISODE_STEPS`）

`ENVIRONMENT.MAX_EPISODE_STEPS` 是**唯一**的 episode 截断来源（`Env` 自己在
`elapsed >= MAX_EPISODE_STEPS` 时结束），默认 15 是为对齐 MeanflowVLN 的 `max_action_len=15`。

改法有三条，任选其一：

```bash
# 1) 评估脚本（会同时改写 EvaluationConfig 与 ENVIRONMENT.MAX_EPISODE_STEPS）
python trajnew/scripts/evaluate.py --split val_unseen --max-steps 30
# 2) 配置键
ENVIRONMENT.MAX_EPISODE_STEPS: 30
# 3) run.py 的 CLI 覆盖
python run.py --exp-config ... --run-type eval ENVIRONMENT.MAX_EPISODE_STEPS 30
```

预算够不够，取决于动作空间而不是指标定义（SPL/GP 始终按**实际**轨迹算）：

| 动作空间 | 每步位移上界 | val_unseen GT 净长（均值 336.6 m）需要 | 实测（200 集） |
|---|---|---|---|
| 连续（我们的 follower） | 当前视野边长的一半（约 50–125 m） | ≈ 5–8 步 | 8/10/15/20/30 步结果**完全相同**：policy 自己在 2–12 步内达到 IoU≥0.6 就 STOP |
| 离散（10 m/步） | 10 m | ≈ 34 步 | 15 步 0 % → 30 步 30 % → 60 步 50 % → 90 步 75 % |

GT 轨迹本身的步数分布（937 集 val_unseen）：均值 5.11 步、最长 12 步；`gt_path_corners` 长度
4–8。所以：

* **连续动作**：15 步已是 GT 的 3 倍，训练/评测按 MeanflowVLN 用 15 即可；想给学习策略留余量
  可设 20–30（指标定义不变，只是允许更长的失败轨迹，SPL 会被拉低，便于发现问题）。
* **离散动作**（SatNav 原生四动作）：15 步物理上不可能跑完 336 m，建议 60–90 步，或改用
  `--policy-mode continuous`。两者结果不能直接对比。
* 预算只影响"截断"，不改 success@0.6 / SPL / GP 的计算方式；调大预算不会让失败变成功，
  只会让失败轨迹更长（SPL 更低）。

### 原始 SatNav 管线的回归验证

为了确认"保留 SatNav 原始逻辑"，在 Detectron2 环境里补装了 `rasterio 1.4.4` + `pyproj 3.7.1`
（SatSim 依赖），然后跑原始基线：

```bash
CUDA_VISIBLE_DEVICES=1 python run.py --exp-config configs/baselines/greedy_agent.yaml \
    --run-type eval EVAL.EPISODE_COUNT 2 GENERATE_VIDEOS false
# → SPL 1.0000  success 1.0000  distance_to_goal 7.0577  path_length 634.3758  2 episodes, 0.62 s
```

原始 `SatSim + VLNTask + Success/SPL/Evaluator` 链路（含 `applications/resources/map.tif`）照常工作，
`trajnew/` 未参与该路径。

---

## 5. 文件

```
trajnew/
├── CONTRACT.md                 # 实现契约（数据/几何/仿真器/任务/指标/运行时规则）
├── geometry.py                 # 坐标、朝向、像素映射、warp 渲染、move_view_corners、内接圆 IoU
├── dataset.py                  # TrajNewDataset → VLNEpisode
├── simulator.py                # TrajNewSimulator（SIMULATOR.CLASS 扩展点）
├── task.py                     # TrajNewTask（TASK.CLASS 扩展点）
├── measures.py                 # evaluate_path + 13 个 Measure 包装
├── policies/goal_follower.py   # 确定性 PolicyAdapter（冒烟/健全性检查用）
├── policies/gt_follower.py     # GT 教师强制 oracle（--policy gt，指标自检）
├── configs/traj_new_eval.yaml
├── scripts/{evaluate,report}.py
├── train.py                    # LoRA / IL 训练入口（--smoke / --dataset）
└── tests/                      # 离线测试 + 黄金样例 fixtures/
```

训练相关（`satnav/training/lora.py`、`satnav/training/base_il_trainer.py`、
`satnav/training/evaluator.py`、`configs/trajnew_lora_train.yaml`、
`configs/trajnew_full_train.yaml`）见第 6 节。

---

## 6. LoRA 微调模式

SatNav 现在支持**架构无关**的 LoRA（`peft` 0.19.1，Detectron2 环境已装）：

```yaml
IL:
  LORA:
    enabled: true          # 总开关；缺省/false 时完全不 import peft，行为与原始 SatNav 一致
    r: 8
    alpha: 16
    dropout: 0.05
    target_modules: null   # null → 自动匹配所有 nn.Linear（include_conv=true 时也匹配 Conv2d）
    bias: none             # none | all | lora_only
    task_type: null        # null → 通用 nn.Module
    freeze_base: true
    save_adapter_only: false
    gradient_checkpointing: false
    include_conv: false
```

* `satnav/training/lora.py`：`LoRAConfig.from_config`、`apply_lora`（幂等、冻结底座、打印可训练比例）、
  `save_lora_adapter` / `load_lora_adapter` / `merge_and_unload` / `describe_lora`。
* `base_il_trainer.py`：在 `policy.to(device)` 与底座权重恢复之后套 LoRA；优化器与梯度裁剪只看
  `requires_grad` 参数；`save_checkpoint` 额外写入 `lora=True`、`lora_config`、`peft_config`、
  `adapter_state_dict`（`save_adapter_only=true` 时 `state_dict=None`）。
* `satnav/training/evaluator.py`：`--run-type eval` 时能正确恢复 full / adapter-only 两种 LoRA 权重，
  并能把普通 ckpt 合并进 LoRA 模型。
* `trajnew/train.py`：`--smoke`（真实 `Seq2SeqPolicy` + LoRA，≥30 步，OOM 自动 8→4→2→1 降 bs）、
  `--prepare-smoke-data`、`--dataset`（真实 `TrajNewDataset` + 渲染器）。

GPU1 实测（`CUDA_VISIBLE_DEVICES=1`，RTX 4090 D）：`bs=8` 无需回退，40 步，
loss `1.3864 → 1.0543`（min 0.8398），峰值显存 **194 MiB**，**81 steps/s**，
可训练参数 `5,664 / 11,353,156 (0.0499%)`。

真实 traj_new 数据（`--dataset`，ResNet18 + GRU，224 px，batch 为轨迹条数）：

| batch_size | 峰值显存 | 说明 |
|---|---|---|
| 2 | 156 MiB | `configs/trajnew_lora_train.yaml` 里的默认 `IL.batch_size` |
| 8 | 444 MiB | 32 条轨迹、6 步 → 4 个 batch，loss 1.3894 → 1.3804 |
| 32 | 1593 MiB | 96 条轨迹 → 3 个 batch，loss 1.3865 → 1.3785 |

24 GB 的 4090 D 上余量极大，真实训练用 `bs=8~16` 足够；换更大底座（ViT/LLM）再按 OOM
逐级降 bs（`--batch-size` 显式覆盖 `IL.batch_size`）。真实数据集把词表从 smoke 的 32
扩到实际大小（示例 146 个 token），`--dataset` 会自动改写
`MODEL.INSTRUCTION_ENCODER.vocab_size`，否则 `nn.Embedding` 会报 device-side assert。

配置驱动的一次完整往返（训练 → 评估恢复 LoRA 权重）：

```bash
CUDA_VISIBLE_DEVICES=1 python run.py --exp-config configs/trajnew_lora_train.yaml --run-type train
CUDA_VISIBLE_DEVICES=1 python run.py --exp-config configs/trajnew_lora_train.yaml --run-type eval \
    EVAL.SPLIT val_seen EVAL.EPISODE_COUNT 3 \
    EVAL.CKPT_PATH output/trajnew_lora_smoke/checkpoints/best.pth
```

> `configs/trajnew_lora_train.yaml` 中 `TORCH_GPU_ID: 0` 是**可见序号**：
> `satnav/training/distributed.py` 用 `torch.cuda.set_device(TORCH_GPU_ID)` 操作可见设备，
> 物理 GPU 由 `CUDA_VISIBLE_DEVICES=1` 固定。**永远用 `CUDA_VISIBLE_DEVICES=1` 启动**，
> 不要写成字面量 1（会触发 `invalid device ordinal`），GPU0 全程不会被占用。

### 全参微调（不套 LoRA）

同一条训练/评估链路，只要 `IL.LORA.enabled: false`，`base_il_trainer` 就回到原生分支；
再打开两个被默认冻结的子模块，才是真正的"全参"：

```yaml
IL:
  LORA: {enabled: false}
  lr: 1e-4                       # 全参比 LoRA 更抖，学习率降一档
MODEL:
  RGB_ENCODER: {trainable: true}
  INSTRUCTION_ENCODER: {fine_tune_embeddings: true}
```

`configs/trajnew_full_train.yaml` 就是 `trajnew_lora_train.yaml` 的全参版本（自包含副本，
因为 `run.py` 只解析一层 `_base_`）。三种用法：

```bash
# A. 现成配置（内置离线数据，≈3 s）
CUDA_VISIBLE_DEVICES=1 python run.py --exp-config configs/trajnew_full_train.yaml --run-type train
CUDA_VISIBLE_DEVICES=1 python run.py --exp-config configs/trajnew_full_train.yaml --run-type eval \
    EVAL.SPLIT val_seen EVAL.EPISODE_COUNT 3 \
    EVAL.CKPT_PATH output/trajnew_full_smoke/checkpoints/best.pth

# B. 真实 traj_new 数据（--full-finetune 自动关 LoRA + 解冻 RGB/embedding）
CUDA_VISIBLE_DEVICES=1 python trajnew/train.py --dataset --full-finetune \
    --split train --limit 64 --batch-size 8 --max-steps 40

# C. smoke（真实 Seq2SeqPolicy，40 步）
CUDA_VISIBLE_DEVICES=1 python trajnew/train.py --smoke --full-finetune
```

GPU1 实测（ResNet18 + GRU + 224 px，batch 为轨迹条数，`--full-finetune`）：

| batch_size | 峰值显存 | 说明 |
|---|---|---|
| 8 | 1409.7 MiB | 64 集/8 步：loss 1.3862 → 0.8325，全程 2.96 s |
| 16 | 2609.0 MiB | 3 步 loss 1.3858 → 1.2877 |
| 32 | 5027.6 MiB | 3 步 loss 1.3879 → 1.2903 |

smoke 40 步：**11,347,492 / 11,347,492 = 100 % 可训练**，588 MiB，52.7 steps/s，
loss 1.3864 → 0.0151。同样 8 步 / bs 8 / 64 集的 LoRA 对照：443.9 MiB、loss 1.3836 → 1.3543。

结论：**全参可以跑**，24 GB 卡上 bs 8→32 只占 1.4→5.0 GiB，余量很大；全参每步学得更快
（可训练参数 2000 倍于 LoRA），代价是显存 ×3.2、过拟合更快。两种模式的 checkpoint 都是
标准 SatNav 格式（全参 ckpt 无 `lora`/`peft_config` 字段），评估端 `run.py --run-type eval`
两条路径都已验证可恢复。

---

## 7. 与 MeanflowVLN 参考实现的已知偏差

1. **oracle_success 无包含检查**：遵循 MeanflowVLN `_eval_item` 源码（`any(progress >= thr)`），
   而契约表格里写的是"同样做包含检查"。如需表格语义，改 `measures.py` 一处即可。
2. **`input_current_direction` 的 >2° 修正**：参考实现用非环形差值，这里用环形差值
   （359° vs 1° 不会误触发）。仅在调用方显式传入不一致朝向时才有区别。
3. **起始高度**取自 `gt_path_corners[0]` 边长，而非 `des_altitude`（后者是目标高度）。
4. **结束条件**由 `MAX_EPISODE_STEPS`（15）/STOP 控制，不实现 MeanflowVLN 内部"预测进度≥0.6 即停"；
   `success` 仍按最后一步内接圆 IoU 判定，`REQUIRE_STOP=false` 时与 MeanflowVLN 一致。
5. **观测尺寸**默认 224（SatNav 默认 RGB 预算），MeanflowVLN 中为可变参数；改 `VIEW_SIZE` 即可对齐。

---

## 8. 测试

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest trajnew/tests -q     # 110 passed
```

覆盖：几何/渲染逐像素一致性、dataset 字段与 episode 构造、仿真器动作与边界拒绝、
`evaluate_path` 对黄金样例（206.88 / 1.0 / 206.4549 / 0.9979 等 4 组）的复现、
包含判定、`TrajNewTask` 13 键指标、官方 `Evaluator` 集成、LoRA 可训练性/保存恢复/合并等价。

---

## 9. 与 SwiftVLN 的衔接

SwiftVLN（`../SwiftVLN`，Qwen2.5-VL-3B + ms-swift）需要的训练数据格式是
`annotations.json` + `<episode>/rgb/*.jpg` + 离散动作序列（0 STOP / 1 前进 10 m /
2 左转 15° / 3 右转 15°）。本适配的渲染器可以直接产出这种数据：
`SwiftVLN/output/make_trajnew_smoke.py` 用 `TrajNewSimulator` 沿 GT 四边形离散走一遍，
生成 448×448 观测和教师动作，并保留 `index.json`（map_name/route_index/全部四边形/地理参数）
供之后算 SPL/GP 用。

SwiftVLN 侧的可运行性结论（LoRA 可跑、全参不可跑）与逐条实测数据见
`../SwiftVLN/output/REPORT_swiftvln_feasibility.md`；对应任务板条目为 task-4。
