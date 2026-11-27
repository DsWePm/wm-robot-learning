# 历史实验的复现代码

[返回代码导览](overview.md)

这些代码保留用于复现已有实验与检查结论，不是当前正在执行的训练方案。个别文件包含当前评估复用的公共工具，下面逐个标明。历史训练和数据采集应在明确任务后手动运行。

## collect_branches.py

位置：`learning/scripts/collect_branches.py`。

从示教或历史 BC 起点在仿真中采集 D4 动作扰动及对应真实后果。

[查看代码原文](../../scripts/collect_branches.py)

保留原因：当前评估仍复用 Recorder 和 step；其采集扰动的主程序属于历史实验。

直接依赖：`learning/src/branching.py`、`learning/src/closed_loop.py`、`learning/src/data_windows.py`、`learning/scripts/eval_bc_closed_loop.py`。

被这些项目模块导入：`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/run_grasp_policy_pilot.py`。

函数入口：

- `step`：执行一个动作并解除环境结束标记，使固定长度分支能完整记录。
- `Recorder.__init__`：建立相机、机械臂、物体、成功标记和动作的轨迹缓冲。
- `Recorder.add`：保存一次真实观测和对应动作，保持所有轨迹字段同步。
- `Recorder.save`：将已记录分支压缩保存为 NumPy 文件。
- `Recorder.arrays`：导出状态、物体位置和成功轨迹，供分支后果判定。
- `match_inits`：重置各候选初始状态，返回其末端位置供匹配示教起点。
- `run_branch`：reset → 重放前缀 → 动作块（或策略闭环 16 步）→ 策略接着跑 n_cont 步。返回 (Recorder, 前缀是否逐位相同, 实际执行的块)。
- `main`：组织本文件执行流程：从示教或历史 BC 起点在仿真中采集 D4 动作扰动及对应真实后果。

## eval_bc_closed_loop.py

位置：`learning/scripts/eval_bc_closed_loop.py`。

在 LIBERO 中运行历史 BC 策略，记录动作、成功率、轨迹和可选录像。

[查看代码原文](../../scripts/eval_bc_closed_loop.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/bc_policy.py`、`learning/src/closed_loop.py`、`learning/src/data_windows.py`、`learning/src/encode_features.py`、`learning/src/run_monitor.py`、`learning/scripts/run_spatial_bc.py`。

被这些项目模块导入：`learning/scripts/collect_branches.py`、`learning/scripts/diagnose_closed_loop_failures.py`。

函数入口：

- `BCRunner.__init__`：加载历史 BC 权重和标准化器，选择匹配的池化或空间视觉编码器。
- `BCRunner.reset`：提供公共策略接口需要的复位钩子；该无记忆 BC 没有待清空状态。
- `BCRunner.act`：编码当前真实画面和机械臂状态，输出还原并裁剪后的七维动作。
- `build_encoders`：构造冻结的池化与空间编码器，供不同历史策略共用。
- `check_state`：核对 state_from_obs 与数据集 observation.state 的约定：按起始末端位置匹配初始状态，重放第一条训练示教，逐维比较。
- `main`：组织本文件执行流程：在 LIBERO 中运行历史 BC 策略，记录动作、成功率、轨迹和可选录像。

## eval_grasp_keypoints.py

位置：`learning/scripts/eval_grasp_keypoints.py`。

评估历史 WM 在抓取关键时刻的视觉预测与后果读出，检查关键摘要是否有预测价值。

[查看代码原文](../../scripts/eval_grasp_keypoints.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/scripts/eval_wm.py`、`learning/src/run_monitor.py`。

被这些项目模块导入：`learning/scripts/run_grasp_policy_pilot.py`。

函数入口：

- `grasp_candidates`：选择训练、验证和测试分区中满足既有抓取条件的分支。
- `group_points`：按任务、示教和分支时刻分组，保持同起点对照对应。
- `describe_curve`：把高度曲线概括为末值、峰值、峰值时刻和末段平均高度。
- `fit_event`：只用训练样本拟合标准化线性事件读出，再返回各分区得分。
- `balanced_acc`：分别计算正负样本命中率，再取均值。
- `score_metrics`：仅用验证分区选择事件阈值，再统计规定分区的识别指标。
- `clustered_difference`：按示教回合聚合配对差异，避免将同一回合的相关样本当作独立证据。
- `forecast_curve`：用冻结世界模型生成未来特征，再读取对应的碗高度曲线。
- `longer_peak_scores`：从同一预测块继续使用意图动作或真实记录动作，比较后续峰值证据。
- `main`：组织本文件执行流程：评估历史 WM 在抓取关键时刻的视觉预测与后果读出，检查关键摘要是否有预测价值。

## eval_route_one_complete_tasks.py

位置：`learning/scripts/eval_route_one_complete_tasks.py`。

从训练未见的完整任务起点对比9000与13000次权重，验收实际松爪撤离并保存Windows并排录像。

[查看代码原文](../../scripts/eval_route_one_complete_tasks.py)

保留原因：重现已完成的9000／13000次20回合；13000现已退役，不作为新评估默认入口。当前检查仍复用其JSON写入工具。

直接依赖：`learning/src/closed_loop.py`、`learning/scripts/collect_branches.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_placement_duration.py`、`learning/src/instruction.py`、`learning/src/joint_data.py`、`learning/scripts/prepare_route_one_subgoals.py`、`learning/src/run_monitor.py`、`learning/scripts/train_route_one.py`。

被这些项目模块导入：`learning/scripts/check_route_one_complete_execution.py`、`learning/scripts/eval_recovery_finetune.py`。

函数入口：

- `write_json`：先写临时文件再替换，避免网页读取到一半的协议或结果。
- `score_completion`：用实际轨迹独立汇总抓起、放盘、松爪和撤离证据，不把命令当动作完成。
- `summarize`：按两份权重报告完整成功与各中间环节，不把环境首次成功当作完整任务成功。
- `comparison_frame`：在相同步号并排展示真实相机、实际开距、环境标记及完整验收结果。
- `write_case_video`：把同一起点两回合逐步写入总录像；短回合结束后仅在视频中定格，不推进仿真。
- `write_index`：生成Windows本地录像索引，按任务起点直接跳到对应对照段落。
- `main`：核对用户批准的样本与权重，运行20回合并记录协议、轨迹、逐步证据和Windows录像。

## eval_route_one_grasp_hold.py

位置：`learning/scripts/eval_route_one_grasp_hold.py`。

复查抓取动作块结尾的抬起证据，在末端姿态保持期间确认碗是否持续抬起。

[查看代码原文](../../scripts/eval_route_one_grasp_hold.py)

保留原因：历史抓取末尾保持观察对照，保留已有报告复现。

直接依赖：`learning/scripts/eval_route_one_paired_grasp.py`。

函数入口：

- `replay_and_hold`：重放已保存抓取动作后保持末端位姿，检查原动作块末尾来不及确认的抬起证据。
- `main`：读取既有配对抓取结果，逐案例复查保持阶段并写出报告。

## eval_route_one_paired_grasp.py

位置：`learning/scripts/eval_route_one_paired_grasp.py`。

从相同抓取起点配对比较两份权重和不同步数来源，保存动作与真实抬起证据。

[查看代码原文](../../scripts/eval_route_one_paired_grasp.py)

保留原因：历史7500／11500抓取对照；当前闭环仍复用抬起阈值与统计函数。

直接依赖：`learning/src/closed_loop.py`、`learning/scripts/collect_branches.py`、`learning/src/route_one_flow.py`、`learning/src/route_one_subgoals.py`、`learning/src/run_monitor.py`、`learning/scripts/train_route_one.py`、`learning/src/world_model.py`。

被这些项目模块导入：`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_grasp_hold.py`、`learning/scripts/eval_route_one_placement_duration.py`、`learning/scripts/eval_route_one_placement_goals.py`、`learning/scripts/eval_route_one_placement_loop.py`。

函数入口：

- `ReplayCase.true_steps`：返回示教起点到所选目标帧的真实控制步数。
- `csv_rows`：读取配对抓取试验的 CSV 清单。
- `select_cases`：按已批准的抓取起点条件筛选案例，并保留对应示教和目标。
- `restore_start`：复原示教前缀到指定起点，必要时把中间真实观测交给回调。
- `execute_block`：在同一起点执行给定动作块，逐步记录观测、动作和环境判定。
- `hold_terminal_pose`：在追加确认步内保持末端绝对位姿和夹爪命令；需要时在碗低于抬起阈值后结束保持。
- `lift_progress`：从真实位置和接触轨迹计算抬升幅度及连续确认帧数。
- `execute_lift_block`：执行动作块并按既有规则补足末尾抬起确认帧，记录保持和提前退出原因。
- `measured_outcome`：汇总真实轨迹的抬升、夹持和放盘指标，不把物体真值反馈给模型。
- `predict_plans`：在相同观测和噪声条件下生成真实步数与自估步数的配对计划。
- `summarize`：按权重和步数来源汇总抬起、接触及动作块结果。
- `main`：执行配对抓取评估并保存计划、真实轨迹和统计。

## eval_route_one_placement_duration.py

位置：`learning/scripts/eval_route_one_placement_duration.py`。

固定已有目标并复用噪声，比较示教步数和模型自估步数生成的单个放盘动作块。

[查看代码原文](../../scripts/eval_route_one_placement_duration.py)

保留原因：历史7500／11500长度对照；当前录像仍复用字体和帧率常量。

直接依赖：`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/eval_route_one_placement_goals.py`、`learning/src/route_one_subgoals.py`、`learning/src/world_model.py`。

被这些项目模块导入：`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/scripts/eval_route_one_placement_loop.py`。

函数入口：

- `comparison_frame`：把相同步数下的示教长度与自估长度录像并排排版，注明结束或冻结状态。
- `append_comparison`：向比较录像写入起始停留和逐控制步画面。
- `paired_noise`：复用上一轮配对噪声，较长动作块沿同一随机流补足；可返回续接随机状态。
- `generate_plan`：固定所选目标，用模型估计长度重新生成动作块，并保留与旧计划可比的初始噪声。
- `summary_for`：按权重汇总单块是否曾触发以及末帧是否满足放盘条件。
- `main`：复原同一批放盘起点，执行两种长度的配对单块并输出 Windows 对比录像和明细。

## eval_route_one_placement_goals.py

位置：`learning/scripts/eval_route_one_placement_goals.py`。

固定示教步数，对比真实目标帧和模型自产目标帧对放盘动作生成的影响。

[查看代码原文](../../scripts/eval_route_one_placement_goals.py)

保留原因：历史7500／11500目标来源对照，保留复现。

直接依赖：`learning/scripts/eval_route_one_paired_grasp.py`、`learning/src/route_one_subgoals.py`、`learning/src/world_model.py`。

被这些项目模块导入：`learning/scripts/eval_route_one_placement_duration.py`。

函数入口：

- `placement_cases`：从已批准示教中筛出未完成放盘的起点，保留示教目标帧与真实剩余步数。
- `generate_plans`：在相同历史、真实长度和初始噪声下，对比示教目标与模型自产目标生成的动作块。
- `measured_placement`：统计整块首次达标、末帧达标及相对盘子的位置变化。
- `summarize`：按权重和目标来源汇总单块放盘判定，区分曾经达标与末帧达标。
- `main`：恢复相同放盘状态，执行两种目标来源对照并保存实际轨迹。

## eval_route_one_placement_loop.py

位置：`learning/scripts/eval_route_one_placement_loop.py`。

从相同放盘起点接续已有首块，再用新观测连续规划，对比 7500 与 11500 步权重并输出 Windows 录像。

[查看代码原文](../../scripts/eval_route_one_placement_loop.py)

保留原因：历史7500／11500放盘接续录像，不是当前9000次补抓方案。

直接依赖：`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/eval_route_one_placement_duration.py`、`learning/src/instruction.py`、`learning/src/route_one_subgoals.py`、`learning/src/wm_data.py`。

函数入口：

- `load_first_plan`：读取上一轮对应权重和案例的首块，确保本轮接续与已有单块试验一致。
- `restore_context`：恢复示教前缀，收集最后八帧实际观测及其已执行动作作为闭环起点。
- `replay_panel`：取回合中指定控制步的画面，已结束一侧使用末帧并标注状态。
- `video_frame`：把两份权重在同一控制步的画面、计划数和结果拼成对比帧。
- `append_episode_video`：为一个案例写入两模型并排录像，并保存指定预览帧。
- `summarize`：按权重汇总连续执行的放盘结果、后续规划次数和短动作块数量。
- `main`：执行九个既有放盘起点的连续反馈对照，保存原始轨迹、统计和 Windows 录像。

## eval_wm.py

位置：`learning/scripts/eval_wm.py`。

评估历史 WM v1 的多步误差、动作反事实、集成预测和可信度校准。

[查看代码原文](../../scripts/eval_wm.py)

保留原因：当前评估仍复用 probe_z 读取相机位置探针；WM v1 评估主流程属于历史实验。

直接依赖：`learning/src/run_monitor.py`、`learning/scripts/train_wm.py`、`learning/src/wm_data.py`。

被这些项目模块导入：`learning/scripts/check_diffusion_sampler.py`、`learning/scripts/diag_diffusion_rollout.py`、`learning/scripts/eval_grasp_keypoints.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/run_grasp_policy_pilot.py`、`learning/scripts/sweep_diffusion_tmax.py`。

函数入口：

- `check_pause`：最多每 2 秒读一次暂停请求；是“立即暂停”就抛异常，由 main 以退出码 75 退出。
- `load`：读取历史世界模型、标准化器及配置，并恢复为评估模式。
- `spearman`：按秩计算两组后果得分的相关程度。
- `Data.__init__`：加载测试序列及采样器，准备误差还原所需的标准化参数。
- `Data.frames`：按缓存行号返回标准化视觉、状态和动作。
- `Data.eef_cm`：将标准化状态还原成末端位置，并从米转换为厘米。
- `img_err`：对空间格子及特征维求视觉预测均方误差。
- `predict`：返回 (feats, states, actions) 列表（每个模型 × 每次采样一份），形状 (B,k,...)。fut_rows 给出未来动作所在的行（路 A 时只用来对齐长度）。
- `bowl_probe`：线性探针：标准化画面特征 (2048) → 碗的位置 (3)。训练分区拟合，验证分区选岭回归系数，返回 (W, b, 测试误差)。
- `probe_z`：把空间视觉特征输入已拟合的位置探针，返回以厘米表示的碗高度。
- `teacher_forced`：A. 测试窗口上的一步损失（每类数据分开），和复制当前帧比。
- `demo_rollouts`：B. 测试示教：给定动作 vs 路 A。
- `branch_tests`：C、D. 测试分支。
- `main`：组织本文件执行流程：评估历史 WM v1 的多步误差、动作反事实、集成预测和可信度校准。

## measure_action_modes.py

位置：`learning/scripts/measure_action_modes.py`。

分析历史意图动作是否存在多种合理模式，对比简单回归与多峰输出的拟合表现。

[查看代码原文](../../scripts/measure_action_modes.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/data_windows.py`。

函数入口：

- `build`：从训练示教构建观测、历史动作和当前动作标签，供多峰性对照使用。
- `Net.__init__`：按回归或混合分布模式构建历史动作预测网络。
- `Net.forward`：输出动作回归值，或混合高斯的权重、均值和尺度。
- `nll`：计算混合高斯对真实动作的负对数似然。
- `train`：固定种子训练一种动作输出方式，并返回验证指标及分布参数。
- `separated`：检查混合分量的距离相对方差是否足够分离，避免把重叠成分当成多峰。
- `main`：组织本文件执行流程：分析历史意图动作是否存在多种合理模式，对比简单回归与多峰输出的拟合表现。

## plot_wm_early_stop.py

位置：`learning/scripts/plot_wm_early_stop.py`。

只读历史训练曲线，比较不同验证指标作为早停依据时会保留的权重位置。

[查看代码原文](../../scripts/plot_wm_early_stop.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

函数入口：

- `load`：读取指定历史模型每次验证的 CSV 指标。
- `simulate`：与 train_wm.py 同样的规则：变好就记下这一步并清零计数，否则计数 + 1，到 PATIENCE 就停。返回（留下的步数，停下的步数）。
- `main`：组织本文件执行流程：只读历史训练曲线，比较不同验证指标作为早停依据时会保留的权重位置。
- `plot`：使用无窗口绘图后端保存早停规则对照图。

## run_baselines.py

位置：`learning/scripts/run_baselines.py`。

运行历史复制与线性残差预测基线，保存逐任务误差与统计区间。

[查看代码原文](../../scripts/run_baselines.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/data_windows.py`、`learning/src/prediction_baselines.py`。

函数入口：

- `main`：组织本文件执行流程：运行历史复制与线性残差预测基线，保存逐任务误差与统计区间。

## run_bc_baseline.py

位置：`learning/scripts/run_bc_baseline.py`。

运行历史 BC 短训练基线，按验证误差选模并记录吞吐、显存和停止原因。

[查看代码原文](../../scripts/run_bc_baseline.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/bc_policy.py`、`learning/src/data_windows.py`、`learning/src/prediction_baselines.py`、`learning/src/train_bc.py`。

函数入口：

- `sync`：在 CUDA 可用时等待设备计算完成，保证计时口径一致。
- `write_csv`：按指定字段顺序保存逐步训练与验证指标。
- `raw_metrics`：原始单位下的指标：连续 6 维 平均绝对误差/真实标准差、相关；夹爪符号准确率。
- `main`：组织本文件执行流程：运行历史 BC 短训练基线，按验证误差选模并记录吞吐、显存和停止原因。

## run_bc_overfit.py

位置：`learning/scripts/run_bc_overfit.py`。

运行历史单回合小样本 BC 拟合及标签错位／乱序对照，检查基础训练链路。

[查看代码原文](../../scripts/run_bc_overfit.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/bc_policy.py`、`learning/src/data_windows.py`、`learning/src/prediction_baselines.py`、`learning/src/train_bc.py`。

函数入口：

- `pick_episodes`：规则（事先定好）：每个任务取"编号最小的训练 episode"，共 2 条。
- `main`：组织本文件执行流程：运行历史单回合小样本 BC 拟合及标签错位／乱序对照，检查基础训练链路。

## run_finetune_layer4.py

位置：`learning/scripts/run_finetune_layer4.py`。

对比冻结与微调 ResNet18 最后一个残差块的历史 BC 和位置读出结果。

[查看代码原文](../../scripts/run_finetune_layer4.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/bc_policy.py`、`learning/src/data_windows.py`、`learning/src/encode_features.py`、`learning/scripts/probe_object_position.py`。

函数入口：

- `stem`：conv1 … layer3：永远冻结的部分。
- `layer3_of`：只计算冻结 ResNet18 的前三组残差块，并按输入顺序返回缓存特征。
- `cache_layer3`：为已有训练与验证示教缓存第三组残差块的输出。
- `FTPolicy.__init__`：组装可选微调的最后残差块、空间压缩层和 BC 动作网络。
- `FTPolicy.spatial`：从缓存中间特征计算最后残差块的空间网格。
- `FTPolicy.forward`：标准化空间网格后压缩并拼接机械臂状态，输出动作。
- `random_shift`：特征图随机平移：四周补边（复制边缘）后随机裁回原尺寸，每个样本独立。
- `run`：在相同历史 BC 配置下训练冻结或微调变体并记录验证表现。
- `main`：组织本文件执行流程：对比冻结与微调 ResNet18 最后一个残差块的历史 BC 和位置读出结果。

## run_foresight_leak_demo.py

位置：`learning/scripts/run_foresight_leak_demo.py`。

复现不同前瞻来源导致的验证与部署差异，作为历史数据泄露诊断。

[查看代码原文](../../scripts/run_foresight_leak_demo.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/bc_policy.py`、`learning/src/data_windows.py`、`learning/src/prediction_baselines.py`、`learning/src/train_bc.py`。

函数入口：

- `main`：组织本文件执行流程：复现不同前瞻来源导致的验证与部署差异，作为历史数据泄露诊断。

## run_grasp_policy_pilot.py

位置：`learning/scripts/run_grasp_policy_pilot.py`。

复现历史路线 A 的三种抓取策略输入对照；它不是当前联合生成策略。

[查看代码原文](../../scripts/run_grasp_policy_pilot.py)

保留原因：当前评估仍复用 Observer 编码相机；路线 A 策略训练主流程属于历史实验。

直接依赖：`learning/src/closed_loop.py`、`learning/scripts/collect_branches.py`、`learning/src/encode_features.py`、`learning/scripts/eval_grasp_keypoints.py`、`learning/scripts/eval_wm.py`、`learning/src/run_monitor.py`。

被这些项目模块导入：`learning/scripts/check_recovery_training.py`、`learning/scripts/eval_holding_judge.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/prepare_holding_wrist_features.py`、`learning/scripts/prepare_recovery_training.py`。

函数入口：

- `forecast`：用历史 WM 预测未来视觉和状态，并汇总高度变化等策略输入。
- `current_input`：从当前空间网格、机器人状态、上一步动作和任务编号构建策略条件。
- `normalized_inputs`：按缓存行号提取并标准化真实视觉、状态与动作历史。
- `prepare`：按真实观测前缀构造历史策略样本，监督标签来自原始示教动作。
- `ChunkPolicy.__init__`：按当前观测、完整前瞻或关键摘要模式建立历史动作块策略。
- `ChunkPolicy.forward`：融合当前观测与所选前瞻表示，输出固定长度动作块。
- `action_loss`：计算六维连续动作 MSE 与夹爪二分类损失的既有加权和。
- `fit_policies`：训练各历史输入对照，使用共同划分及验证规则保存权重。
- `Observer.__init__`：加载冻结视觉编码器、PCA 与训练标准化参数。
- `Observer.features`：将真实画面编码为逐格子 PCA 特征，供历史策略和 WM 共用。
- `evaluation_points`：读取配对抓取起点清单，并去除重复的任务、回合和时刻。
- `run_point`：从指定真实回放前缀开始，执行某一种历史策略并记录抓取结果。
- `read_control_trials`：只复用输入条件未受关键摘要读出改动影响的既有对照结果。
- `evaluate`：加载历史各策略，在同一批抓取起点执行并保存配对轨迹。
- `summarize`：按策略输入模式汇总抬起结果、步数与配对差异。
- `main`：组织本文件执行流程：复现历史路线 A 的三种抓取策略输入对照；它不是当前联合生成策略。

## run_spatial_bc.py

位置：`learning/scripts/run_spatial_bc.py`。

复现池化视觉向量与空间视觉网格的历史 BC 对照，检查保留位置结构的效果。

[查看代码原文](../../scripts/run_spatial_bc.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/bc_policy.py`、`learning/src/data_windows.py`、`learning/src/encode_features.py`、`learning/src/prediction_baselines.py`。

被这些项目模块导入：`learning/scripts/eval_bc_closed_loop.py`。

函数入口：

- `cache_spatial`：编码并缓存空间特征；已存在的文件跳过。返回新编码的帧数与用时。
- `load_spatial`：按示教表行号加载空间特征，仅填指定分区的回合。
- `Conv1x1Policy.__init__`：构造逐格子共享的通道压缩层和拼接机械臂状态的动作网络。
- `Conv1x1Policy.forward`：把展平的空间网格还原为二维格子，经通道压缩后输出动作。
- `run`：固定种子运行池化或空间输入的历史 BC 对照。
- `main`：组织本文件执行流程：复现池化视觉向量与空间视觉网格的历史 BC 对照，检查保留位置结构的效果。

## summarize_wm_v1.py

位置：`learning/scripts/summarize_wm_v1.py`。

汇总历史 WM v1 的多种变体与随机种子结果，生成误差表和预测曲线。

[查看代码原文](../../scripts/summarize_wm_v1.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

函数入口：

- `load`：读取指定历史评估 JSON，缺失结果返回空值供汇总跳过。
- `get`：按点分隔路径提取嵌套字典或列表中的结果。
- `stat`：计算不同种子的均值、最小值与最大值，并按指定精度呈现。
- `main`：组织本文件执行流程：汇总历史 WM v1 的多种变体与随机种子结果，生成误差表和预测曲线。
- `plot`：用无窗口绘图后端保存历史多步误差曲线。

## sweep_diffusion_tmax.py

位置：`learning/scripts/sweep_diffusion_tmax.py`。

在验证集上分析历史扩散采样的噪声起点，输出不同设置的误差对照。

[查看代码原文](../../scripts/sweep_diffusion_tmax.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/scripts/eval_wm.py`、`learning/src/wm_data.py`。

函数入口：

- `main`：组织本文件执行流程：在验证集上分析历史扩散采样的噪声起点，输出不同设置的误差对照。

## train_wm.py

位置：`learning/scripts/train_wm.py`。

复现历史 WM v1 的教师强制训练、各变体和验证早停流程。

[查看代码原文](../../scripts/train_wm.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/run_monitor.py`、`learning/src/wm_data.py`、`learning/src/world_model.py`。

被这些项目模块导入：`learning/scripts/eval_wm.py`。

函数入口：

- `merge`：递归合并基础配置与变体覆盖项，返回独立副本。
- `load_cfg`：读取历史 WM 配置并应用指定变体的覆盖参数。
- `build_model`：按历史配置构造世界模型及可选的位置读出探针。
- `evaluate`：用固定随机流评估历史模型的验证损失和动作识别指标。
- `main`：组织本文件执行流程：复现历史 WM v1 的教师强制训练、各变体和验证早停流程。
- `save_resume`：续训需要的全部状态。少存任何一样，接着训都会和不暂停时不一样（见 logbook 的说明）。
- `copy_baseline`：计算复制当前帧作为未来预测的验证误差，作为历史模型参照。
- `train_loop`：返回 (训到的步数, 是否因暂停而停)。state 进来时是续训的循环状态（新训练是空的），出去时是最新的循环状态。
- `save_outputs`：保存历史权重、曲线和训练状态，保持既有实验产物格式。

## bc_policy.py

位置：`learning/src/bc_policy.py`。

定义历史单步行为克隆策略、观测与动作标准化、监督损失及推理接口。

[查看代码原文](../../src/bc_policy.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

被这些项目模块导入：`learning/scripts/check_bc.py`、`learning/scripts/check_bc_baseline.py`、`learning/scripts/check_bc_overfit.py`、`learning/scripts/eval_bc_closed_loop.py`、`learning/scripts/run_bc_baseline.py`、`learning/scripts/run_bc_overfit.py`、`learning/scripts/run_finetune_layer4.py`、`learning/scripts/run_foresight_leak_demo.py`、`learning/scripts/run_spatial_bc.py`、`learning/src/train_bc.py`。

函数入口：

- `BCPolicy.__init__`：按输入维度、隐藏宽度和层数构造单步动作回归网络。
- `BCPolicy.forward`：将标准化观测送入多层感知机，返回各动作维的回归值。
- `bc_loss`：连续 6 维与夹爪分开算 MSE，再加权相加。返回 (总损失, 分项字典)。
- `Normalizer.__init__`：保存观测和动作的均值、缩放系数，并转换成浮点张量。
- `Normalizer.from_train_stats`：由训练分区统计量构造标准化器；夹爪维保持原始的正负一语义。
- `Normalizer.norm_obs`：按训练均值与尺度标准化观测，并与输入张量保持相同设备。
- `Normalizer.norm_action`：把原始动作转换为训练回归目标，夹爪维使用预设的恒等缩放。
- `Normalizer.denorm_action`：把预测的标准化动作还原为环境接受的控制量。
- `Normalizer.state_dict`：复制标准化张量为可保存的字典，避免后续修改影响已取出的状态。
- `Normalizer.from_state_dict`：从权重文件保存的四组统计量恢复标准化器。
- `predict_action`：推理：原始观测 (B, input_dim) → 原始单位的动作 (B, 7)。

## branching.py

位置：`learning/src/branching.py`。

生成 D4 扰动动作块、检查分支起点并统计真实后果；扰动动作不作为当前联合生成的模仿标签。

[查看代码原文](../../src/branching.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

被这些项目模块导入：`learning/scripts/audit_recovery_sources.py`、`learning/scripts/collect_branches.py`。

函数入口：

- `gripper_keypoints`：示教动作 (L, 7) → (抓取步, 松开步)。抓取 = 第一次从张开（≤0）变成闭合（>0）的那一步的下标；
- `translate_chunk`：整块平移偏置：在位置 3 维上加一个恒定偏置，使末端在 16 步内偏 1–3 cm，方向以水平为主。返回 (新块, 参数)。
- `flip_gripper_chunk`：夹爪翻转：在块内随机一个长 3–8 步的窗口里把夹爪命令取反（提前闭合、该闭不闭、中途松开都由此产生）。
- `corr_noise_chunk`：时间上平滑的噪声：在 4 个等距节点上取正态随机值，中间线性插值，加到位置和姿态上；夹爪不变。
- `random_chunk`：随机动作块：位置、姿态各维在 [-0.5, 0.5] 均匀独立取值；夹爪沿用基础块（避免每步乱开合）。
- `choose_other`：按起点策略来源选择一种已配置的非示教扰动，返回扰动名称。
- `prefix_ok`：分支点前缀是否合理。bowl、eef：(T, 3) 位置轨迹；success：(T,) 布尔；rest：落稳后的基准下标。返回 (是否合理, 原因)。
- `sample_points`：一条示教（长度 L 个动作）上取 3 个重放分支点：抓取前 2 个、松开前 1 个（没有松开时刻就改为全程均匀 1 个）。
- `outcome`：一条分支的后果（与 E1 的失败阶段同一套阈值）：bowl、plate (T, 3)，success (T,)；

## data_windows.py

位置：`learning/src/data_windows.py`。

读取示教表，按完整回合划分数据，建立不跨回合的窗口并计算训练集统计量。

[查看代码原文](../../src/data_windows.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

被这些项目模块导入：`learning/exercises/check_splits_basics.py`、`learning/scripts/analyze_action_effect.py`、`learning/scripts/audit_init_match_determinism.py`、`learning/scripts/audit_replay_alignment.py`、`learning/scripts/check_baselines.py`、`learning/scripts/check_bc.py`、`learning/scripts/check_bc_baseline.py`、`learning/scripts/check_bc_overfit.py`、`learning/scripts/check_splits.py`、`learning/scripts/collect_branches.py`、`learning/scripts/eval_bc_closed_loop.py`、`learning/scripts/make_splits.py`、`learning/scripts/measure_action_modes.py`、`learning/scripts/run_baselines.py`、`learning/scripts/run_bc_baseline.py`、`learning/scripts/run_bc_overfit.py`、`learning/scripts/run_finetune_layer4.py`、`learning/scripts/run_foresight_leak_demo.py`、`learning/scripts/run_spatial_bc.py`、`learning/src/prediction_baselines.py`、`learning/src/train_bc.py`。

函数入口：

- `EpisodeTable.episodes_by_task`：把表中回合按任务编号分组，返回各任务排序后的回合列表。
- `load_table`：加载指定任务的示教表，按回合与帧排序并建立每个回合的行号索引。
- `split_episodes`：每个任务分别随机划分（任务分层）；每任务至少 1 个验证、1 个测试 episode。
- `window_starts`：返回窗口起点（在表中的行号）：对每个 episode，t = 0 .. L-1-horizon；长度不足的 episode 不产生窗口。
- `get_window`：取起点 row 的窗口：states (H+1, 8)、actions (H, 7)；若越界或跨 episode 立即报错。
- `episodes_digest`：对排序后的回合编号计算摘要，用于检查数据划分是否发生变化。
- `compute_stats`：只用给定 episode（应为训练分区）的帧计算均值与标准差；delta 为单步状态变化 s_{t+1}-s_t。
- `normalize`：按给定均值和标准差进行标准化，加入小量避免除零。

## prediction_baselines.py

位置：`learning/src/prediction_baselines.py`。

实现复制与岭回归的一步预测基线，包括训练集标准化、按回合交叉验证和误差统计。

[查看代码原文](../../src/prediction_baselines.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/data_windows.py`。

被这些项目模块导入：`learning/scripts/check_baselines.py`、`learning/scripts/check_bc.py`、`learning/scripts/check_bc_baseline.py`、`learning/scripts/check_bc_overfit.py`、`learning/scripts/run_baselines.py`、`learning/scripts/run_bc_baseline.py`、`learning/scripts/run_bc_overfit.py`、`learning/scripts/run_foresight_leak_demo.py`、`learning/scripts/run_spatial_bc.py`、`learning/src/train_bc.py`。

函数入口：

- `load_feature_rows`：把缓存的特征摆成与表 (table) 的行一一对应的矩阵 (N, 512)。
- `Transitions.take`：按给定下标同步切分转移字段，保持状态、动作、特征和回合编号对应。
- `build_transitions`：单步转移 (t -> t+1)：每个 episode 取 t = 0 .. L-2，下一步一定在同一个 episode 里。
- `fit_scales`：z/s/a 的均值和标准差取训练 episode 的全部帧（与 d2-h4 的 train_stats.json 同口径）；Δ 的统计取训练转移。
- `design_matrix`：输入 X = 标准化后的 [z_t, s_t, (a_t)]。
- `delta_targets`：回归目标：标准化后的变化量 (Δ-均值)/标准差。让每一维在损失里权重相当，不被"变化大的维"淹没。
- `copy_predict`：复制基线：预测下一步 = 这一步。
- `Ridge.__init__`：保存岭回归正则系数。
- `Ridge.fit`：中心化输入与标签后拟合岭回归，保存均值和回归系数。
- `Ridge.predict`：应用已拟合的中心化线性模型，返回原标签单位的预测。
- `choose_lambda`：训练分区内部的"按 episode 分组"K 折交叉验证：每折留出几个完整 episode，用其余的拟合，在留出的上评估。
- `LinearResidual.__init__`：保存视觉和状态各自的正则系数，以及是否使用动作条件。
- `LinearResidual.fit`：为视觉与机械臂状态分别拟合标准化变化量模型，并保存训练统计量。
- `LinearResidual.predict`：分别预测视觉与状态变化并还原尺度，返回下一帧特征和状态。
- `select_lambdas`：分别为 latent 目标和 state 目标选 λ（用训练分区内部的分组交叉验证）。
- `mse_per_dim`：每一维的均方误差，单位 = 训练分区里该量自己的标准差（所以不同方法、不同维可以直接比）。
- `sq_err_per_transition`：每个转移一个数：该转移上所有维的平方误差的平均（单位同 mse_per_dim），latent 和 state 各一列。
- `bootstrap_ratio`：误差比值 Σerr_method / Σerr_reference 的 95% 区间。按 episode 整条重抽样（有放回）：
- `fit_and_time`：选 λ、拟合，并记录训练预算（耗时、参数个数）。

## train_bc.py

位置：`learning/src/train_bc.py`。

提供历史行为克隆训练的数据加载、模型构建、优化器、训练步骤及续训接口。

[查看代码原文](../../src/train_bc.py)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。

直接依赖：`learning/src/bc_policy.py`、`learning/src/data_windows.py`、`learning/src/prediction_baselines.py`。

被这些项目模块导入：`learning/scripts/check_bc.py`、`learning/scripts/check_bc_baseline.py`、`learning/scripts/check_bc_overfit.py`、`learning/scripts/run_bc_baseline.py`、`learning/scripts/run_bc_overfit.py`、`learning/scripts/run_foresight_leak_demo.py`。

函数入口：

- `load_config`：读取 YAML 训练配置，返回参数字典。
- `set_seed`：固定本次训练使用的随机状态。
- `build_data`：读表和冻结特征，算训练统计，返回各分区的 (标准化观测 X, 标准化动作 Y)。
- `make_loader`：DataLoader：训练集 shuffle=True 并用固定种子的生成器，保证数据顺序可复现。
- `build_model`：按配置的输入维度和网络宽度构建历史 BC 策略。
- `build_optimizer`：按训练配置构造优化器，保持续训所需的参数分组。
- `train_step`：一次更新：前向 → 损失 → 反向 → 梯度裁剪（记录裁剪前的范数）→ 参数更新。返回标量字典。
- `evaluate`：在整个 loader 上算平均损失（按样本数加权）；eval 模式、不记录梯度。
- `train_loop`：简单的按"更新次数"计的训练循环；loader 取完一遍就从头再来。返回历史记录列表。
- `save_checkpoint`：保存：权重、优化器状态（Adam 的动量等，续训要用）、更新步数、实际生效的配置、标准化参数、统计索引。
- `load_checkpoint`：加载 checkpoint，返回 (model, optimizer, normalizer, step, ckpt)。用 weights_only=True 只允许张量和基础类型，更安全。
- `smoke`：用少量合成样本检查 BC 前向、反向和保存加载接口。
- `main`：读取命令行配置，执行历史 BC 接口的检查或训练入口。

## world-model-roadmap.html

位置：`world-model-roadmap.html`。

历史学习计划的独立网页，保存个人完成进度并导出计划；不作为当前模型架构或训练配置。

[查看代码原文](../../../world-model-roadmap.html)

保留原因：已有报告与实验记录仍需要这份代码复现，不表示继续采用历史方案。
