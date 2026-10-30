# 任务卡（d2-h3）

日期：2026-10-30　映射文件：[tasks.yaml](../configs/tasks.yaml)　生成脚本：[build_task_manifest.py](../scripts/build_task_manifest.py)

## 结论

- 两个任务的物体和目标完全相同（把黑碗放到盘子上），**唯一的区别是两个碗一开始放在哪里**，语言指令只是描述其中一个碗的位置。
- 因为不同任务的碗摆放不同，**仅凭图像就能区分任务，不需要语言**。所以这两个任务**不能用来证明"语言控制"**：本研究**不宣称语言泛化**，只把语言当作输入的一部分（符合路线图退出条件：找不到场景相同、语言不同的任务时，仍做两任务，标"语言证据不足"）。
- 每个任务有 45、46 条示教，远多于"至少 3 条"的要求，也低于 50 的初始上限，所以**全部使用，不需要收缩**。
- `task_index`、`episode_index` 等编号**不进入策略输入**。

## 任务卡 1：数据集 task_index = 34

| 项 | 内容 |
|---|---|
| LIBERO 任务 | `libero_spatial` 套件内序号 0 |
| 任务名 | `pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate` |
| 语言（数据集与 LIBERO 逐字相同） | pick up the black bowl between the plate and the ramekin and place it on the plate |
| BDDL 里的语言 | Pick the akita black bowl between the plate and the ramekin and place it on the plate（措辞略有不同，BDDL 是任务定义文件，训练和评测用的是上一行的 task 语言） |
| 目标碗 `akita_black_bowl_1` 的初始位置 | 盘子与小碟之间（`between_plate_ramekin_region`） |
| 另一个碗 `akita_black_bowl_2` | 小碟旁边（`next_to_ramekin_region`） |
| 目标 | `On(akita_black_bowl_1, plate_1)` |
| 示教条数 | 45 条（episode 编号 1272–1679，不连续），长度 75–168 帧，平均 99.7 |

## 任务卡 2：数据集 task_index = 38

| 项 | 内容 |
|---|---|
| LIBERO 任务 | `libero_spatial` 套件内序号 2 |
| 任务名 | `pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate` |
| 语言（数据集与 LIBERO 逐字相同） | pick up the black bowl from table center and place it on the plate |
| BDDL 里的语言 | Pick the akita black bowl from table center and place it on the plate |
| 目标碗 `akita_black_bowl_1` 的初始位置 | 桌子中央（`table_center`） |
| 另一个碗 `akita_black_bowl_2` | 盘子旁边（`next_to_plate_region`） |
| 目标 | `On(akita_black_bowl_1, plate_1)` |
| 示教条数 | 46 条（episode 编号 1283–1686，不连续），长度 93–143 帧，平均 116.2 |

## 成功定义（两个任务相同）

环境判定 `check_success()`：目标 `On(碗 1, 盘子)` 成立，即同时满足（读自 LIBERO 源码，见 [d1-tips.md](../notes/d1-tips.md) 的 Tip 10）：

1. 碗中心的高度不高于盘子中心；
2. 两个物体在物理仿真里接触；
3. 两者中心的水平距离小于 0.03 米。

成败来自仿真器内部坐标和接触，不看图像，**推理时不可用**（见 [research-question.md](research-question.md)）。

## 两个任务的场景差异

我把两个 BDDL 文件逐行对比，**全部差异只有 3 处**：

| 差异 | 任务 34 | 任务 38 |
|---|---|---|
| 语言一句 | between the plate and the ramekin | from table center |
| 碗 1（目标碗）的初始区域 | 盘子与小碟之间 | 桌子中央 |
| 碗 2（干扰碗）的初始区域 | 小碟旁边 | 盘子旁边 |

盘子、饼干盒、小碟、柜子、灶台的位置设置完全相同，目标也完全相同。仿真初始状态里每个物体还有 2 厘米量级的随机摆放范围，肉眼几乎分辨不出同一任务内部的区别（见 `reports/task-views/` 的图）。

## 混杂风险

| 风险 | 说明 | 处理 |
|---|---|---|
| **背景/布局泄漏任务** | 两个任务的碗摆放不同，模型只看图像就能判断是哪个任务，不需要读语言 | 不宣称语言控制；评估时语言只是辅助输入 |
| **task_index 泄漏** | 如果编号进了输入，模型直接按编号记忆 | 编号不进入策略输入（`tasks.yaml` 里已写明） |
| **示教起点与测试 init 重合** | 示教是否从官方 50 个 init 状态出发未知，若重合，测试 init 会和训练示教相关 | 见下方"已做的检查"；未排除，D2 后续继续核对 |
| **示教不一定都成功** | 默认 LIBERO 示教都是成功演示，未逐条回放 | 仅回放了 episode 1272，一次成功；逐条回放需要约 20 分钟，留作待办 |
| **两个任务示教长度不同** | 任务 38 平均更长（116.2 对 99.7 帧） | 划分时按任务分层，统计分任务报告 |

## 已做的检查：示教起点能否对应官方 init

做法：对每个任务的 50 个官方 init，重置后（空动作 0 步和 10 步两种）读机械臂末端位置，与每条示教的第 0 帧末端位置比最近距离（只比了机械臂位置，**没有比物体位置**）。

| 任务 | 最近距离 最小 / 中位数 / 最大 | 第二近距离中位数 | 各 init 之间末端位置的标准差 |
|---|---|---|---|
| 34 | 0.6 / 5.2 / 17.3 毫米（10 步后） | 6.8 毫米 | 约 8–11 毫米 |
| 38 | 0.7 / 4.9 / 9.2 毫米（10 步后） | 6.3 毫米 | 约 7–13 毫米 |

**解读**：如果示教精确地从某个官方 init 出发，最近距离应该接近 0，而且明显小于第二近距离。实测最近和第二近只差约 1.5 毫米，都在各 init 本身的离散程度（约 10 毫米）之内，**没有发现一一对应的证据**。这只说明机械臂的起点不能唯一匹配，物体位置没有比较，所以**泄漏风险没有排除**。

## 还没做或未确认

- 示教是否从官方 init 出发（需要比较物体位置，或把视频第 0 帧与各 init 的渲染逐一比对，后者要下载 10 对视频文件，约 500MB，粗估）。
- 逐条回放示教验证成功（约 20 分钟）。
- 语言信号的有效性：本研究不检验。
