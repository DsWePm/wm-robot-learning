# 环境、数据与模型探测

[返回代码导览](overview.md)

这些脚本供排查数据、GPU、渲染、对齐和模型接口时手动运行。没有被训练脚本直接导入，不代表没有用途；运行入口请先看文件头，其中一些会写报告或启动仿真。

## analyze_action_effect.py

位置：`learning/scripts/analyze_action_effect.py`。

分析 D4 真实分支中动作差异与后果差异的关系，检查动作信息能否解释后果。

[查看代码原文](../../scripts/analyze_action_effect.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/data_windows.py`。

函数入口：

- `ridge_r2`：只用训练样本拟合标准化岭回归，计算留出后果的解释度。
- `main`：组织本文件执行流程：分析 D4 真实分支中动作差异与后果差异的关系，检查动作信息能否解释后果。

## analyze_branches.py

位置：`learning/scripts/analyze_branches.py`。

汇总 D4 扰动分支的覆盖、起点和后果，生成数据质量报告。

[查看代码原文](../../scripts/analyze_branches.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/closed_loop.py`。

函数入口：

- `b`：把 CSV 中的布尔字符串或数字标记转换为布尔值。
- `main`：组织本文件执行流程：汇总 D4 扰动分支的覆盖、起点和后果，生成数据质量报告。

## analyze_closed_loop.py

位置：`learning/scripts/analyze_closed_loop.py`。

比较历史闭环策略的成功率、配对差异和失败阶段。

[查看代码原文](../../scripts/analyze_closed_loop.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

函数入口：

- `wilson`：根据成功次数与总次数计算二项成功率的 Wilson 区间。
- `mcnemar`：统计同起点两策略的不一致结果，计算配对成功差异的检验概率。
- `main`：组织本文件执行流程：比较历史闭环策略的成功率、配对差异和失败阶段。

## analyze_route_one_failures.py

位置：`learning/scripts/analyze_route_one_failures.py`。

只读既有路线一放盘对照，分析 7500 与 11500 次权重的失败过程。

[查看代码原文](../../scripts/analyze_route_one_failures.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

函数入口：

- `read_csv`：读取已有 CSV，兼容 Windows 输出中的 UTF-8 字节序标记。
- `load_trace`：加载一条已保存轨迹和对应计划日志，不改变原始产物。
- `distance_series`：由离线真实坐标计算碗盘水平中心距和高度差，单位为厘米。
- `trajectory_summary`：汇总既有成功、夹爪、位移和计划数量，明确动作前后的帧号。
- `plan_details`：将每次计划与真实执行起止位置配对，保留长度及判断置信度。
- `compare_saved_conditions`：核对既有目标与步数对照的起点、目标及噪声是否一致，防止把不同条件当成配对。
- `training_metrics`：读取两份权重当时的训练和验证指标，不重新评估或改动选模规则。
- `audit_supervision`：核对首训标签摘要，统计完整示教中哪些合爪后张开动作实际进入监督。
- `write_csv`：按统一字段顺序保存分析表，便于人工筛选每次计划。
- `plot_traces`：绘制首块与首次松爪附近的距离、高度和夹爪命令，完整数据仍保存在 CSV。
- `contact_sheet`：导出真实相机画面对照；提前结束一侧明确标注末帧，不伪造后续观测。
- `write_report`：写旧权重调查报告，并复制已有修复说明和小型证据供 Windows 阅读。
- `main`：执行只读调查并保存可复查证据，不修改权重或控制逻辑。

## audit_episode.py

位置：`learning/scripts/audit_episode.py`。

审计示教帧、动作、时间戳、数值范围和状态动作关系，检查训练数据基础约定。

[查看代码原文](../../scripts/audit_episode.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

函数入口：

- `check`：检查给定条件并记录结果；失败时保留诊断提示。
- `diag_corr`：逐位置轴计算两组向量的相关系数，检查动作与位移对应关系。

## audit_holding_contacts.py

位置：`learning/scripts/audit_holding_contacts.py`。

独立核对接触补采的完整覆盖、原轨迹对齐、稀疏接触索引与源文件摘要；不制作持物标签或训练。

[查看代码原文](../../scripts/audit_holding_contacts.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/holding_contact.py`。

函数入口：

- `digest`：流式核对原录制和新证据文件，确认没有被静默替换。
- `rows`：读取分区与逐示教索引，不重排或修改任何正式训练清单。
- `replay_ids`：按分区、任务与示教编号核对集合，避免训练验证混入或重复记录。
- `audit_replay`：逐帧复算保存的接触，并独立核对原动作、状态与成功标记完全一致。
- `main`：在采集完成后检查全部53条证据，输出分区统计与逐条审计，不评价模型成功率。

## audit_holding_wrist_data.py

位置：`learning/scripts/audit_holding_wrist_data.py`。

独立核对腕部与固定相机的53条示教、标签、状态、动作和标准化完全相同，只允许视觉特征变化。

[查看代码原文](../../scripts/audit_holding_wrist_data.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/holding_data.py`。

函数入口：

- `audit`：逐项比较两个正式配置的数据，拒绝分区、目标标签、物理历史或训练数字的任何差异。

## audit_init_match_determinism.py

位置：`learning/scripts/audit_init_match_determinism.py`。

核对示教初始状态匹配与仿真重放的确定性，比较重复重放的位置差异。

[查看代码原文](../../scripts/audit_init_match_determinism.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/audit_replay_alignment.py`、`learning/src/data_windows.py`。

函数入口：

- `replay_pos`：按指定复位方式恢复初始状态并重放动作，返回逐步末端位置。
- `main`：组织本文件执行流程：核对示教初始状态匹配与仿真重放的确定性，比较重复重放的位置差异。

## audit_recovery_expansion.py

位置：`learning/scripts/audit_recovery_expansion.py`。

重放已批准的73个训练区候选，核对真实空手与先前持物证据；不生成新老师动作、不训练。

[查看代码原文](../../scripts/audit_recovery_expansion.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/closed_loop.py`、`learning/scripts/collect_holding_contacts.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/src/holding_labels.py`、`learning/src/run_monitor.py`。

被这些项目模块导入：`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/qualify_recovery_evaluation.py`。

函数入口：

- `make_contact_env`：创建原控制和动力学配置的无图像环境，官方初始状态与布局种子不改变。
- `ContactReplay.__init__`：建立实际几何组并录第0帧；物体真值只供此次离线筛选。
- `ContactReplay.append`：记录当前观测和所有目标接触，保持观测数比动作数多一。
- `ContactReplay.step`：逐条执行原记录动作；不修改命令、不插入控制步。
- `ContactReplay.arrays`：导出足够重算已有持物标签的物理证据，不包含图像。
- `ContactReplay.metadata`：保存全夹爪和左右指接触编号的解释，便于复算而非依赖脚本分类字符串。
- `load_physical`：仅解压原轨迹物理数组，不读大图像，也不改动源文件。
- `inspect_candidate`：精确重放候选完整前缀，使用已有因果接触标签确认接管帧和先前是否拿稳。
- `validate_scope`：固定本轮73分支授权，排除旧验证／测试／挑战起点，拒绝重复源文件。
- `main`：逐一审计73个已存候选；接管条件和持物标签均沿用原值，不采老师动作。

## audit_recovery_sources.py

位置：`learning/scripts/audit_recovery_sources.py`。

只读排查既有D4训练记录的重新合爪与完整松爪撤离证据，列出待复查教材，不生成动作标签或开训。

[查看代码原文](../../scripts/audit_recovery_sources.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/branching.py`、`learning/src/holding_data.py`、`learning/scripts/prepare_route_one_recovery_review.py`、`learning/src/route_one_subgoals.py`。

函数入口：

- `audit`：仅扫描原训练分区，描述候选与挑战起点重叠；不把BC接续或扰动动作自动当成正确示教。
- `main`：只执行待审阅资料整理，不修改旧数据划分或监督标签。

## audit_replay_alignment.py

位置：`learning/scripts/audit_replay_alignment.py`。

逐步重放示教并比较状态、图像及时间对齐，验证一个数据帧对应一个控制步。

[查看代码原文](../../scripts/audit_replay_alignment.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/data_windows.py`、`learning/src/encode_features.py`。

被这些项目模块导入：`learning/scripts/audit_init_match_determinism.py`。

函数入口：

- `make_env`：创建用于对齐审计的双相机 LIBERO 仿真环境。
- `reset_to`：设置指定初始状态并清零回合计数，返回审计起点观测。
- `success`：读取环境任务判定，旧接口不可用时按未成功处理。
- `img`：将固定相机像素翻转到与示教缓存一致的方向。
- `encode`：分批预处理并编码真实相机帧，返回 CPU 特征。
- `replay`：执行指定动作展开方式，收集位置、夹爪、画面及首次成功步。
- `main`：组织本文件执行流程：逐步重放示教并比较状态、图像及时间对齐，验证一个数据帧对应一个控制步。

## audit_right_finger.py

位置：`learning/scripts/audit_right_finger.py`。

从旧 9000 与新 30000 回合复核左右指接触、手部位置和历史画面，不启动模型、仿真或训练。

[查看代码原文](../../scripts/audit_right_finger.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/holding_labels.py`。

函数入口：

- `sha`：对已经保存的文件计算摘要，避免误用其他回合的接触记录。
- `first`：返回最早成立的观测帧，整段没有发生时留空。
- `load_arrays`：按需读取已有数组，不为几何计算加载整段图像。
- `read_pair_member`：核对原执行、接触组和真值标注；只在旧模型中使用当时另存的接触补采结果。
- `pad_geometry`：读取随实验环境安装的 Panda 夹爪几何，使用机器人末端坐标轴和 grip_site 的记录原点。
- `geometry`：从末端位姿和实际两指位置重建指垫中心，用旧回合真实接触点核验坐标变换。
- `contact_plan`：按控制步查找产生右指首次接触的已执行动作和所属计划，附上接触后的第一次控制检查。
- `describe`：逐事件给出指垫与目标碗的相对位置；第 34 帧是四例新模型首次合爪前的共同观测。
- `load_all`：同起点对齐所有记录。先按接触记录确定四个单侧回合，再读取完整的两个历史开发组。
- `save_evidence`：保存逐局接触与位置数据，保留没有发生的事件为空值。
- `frame_payload`：按已有事件导出两路未标画的 RGB 观测，接触与时间文字在网页中单独显示。
- `export_review`：把四个失败现场和任务 38 的旧成功参照放进一份本机可打开的网页，不上传录像。
- `draw_comparison`：分别画出右指初触时左指的平距和高度。任务 38 的成功参照逐一起点标明。
- `main`：只读执行取证，输出对照数据、检查证据和可选的 Windows 画面对照。

## bench_render.py

位置：`learning/scripts/bench_render.py`。

测量真实 LIBERO 场景在不同分辨率下的控制与双相机渲染耗时，用于排查仿真性能。

[查看代码原文](../../scripts/bench_render.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

## build_task_manifest.py

位置：`learning/scripts/build_task_manifest.py`。

读取任务描述和官方初始状态，为目标任务生成可复现的任务清单。

[查看代码原文](../../scripts/build_task_manifest.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

函数入口：

- `parse_bddl`：从任务描述提取物体初始区域和目标关系，供清单标注。

## check_baselines.py

位置：`learning/scripts/check_baselines.py`。

验证一步预测基线的数据划分、岭回归、误差计算和统计接口。

[查看代码原文](../../scripts/check_baselines.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/data_windows.py`、`learning/src/prediction_baselines.py`。

函数入口：

- `check`：检查给定条件并记录结果；失败时保留诊断提示。

## check_bc.py

位置：`learning/scripts/check_bc.py`。

验证行为克隆模型、标准化、损失、训练步骤与权重保存加载。

[查看代码原文](../../scripts/check_bc.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/bc_policy.py`、`learning/src/data_windows.py`、`learning/src/prediction_baselines.py`、`learning/src/train_bc.py`。

函数入口：

- `check`：检查给定条件并记录结果；失败时保留诊断提示。

## check_bc_baseline.py

位置：`learning/scripts/check_bc_baseline.py`。

检查历史 BC 短训练产物、验证集选模、训练上限和结果记录。

[查看代码原文](../../scripts/check_bc_baseline.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/bc_policy.py`、`learning/src/data_windows.py`、`learning/src/prediction_baselines.py`、`learning/src/train_bc.py`。

函数入口：

- `check`：检查给定条件并记录结果；失败时保留诊断提示。
- `read_csv`：读取训练曲线并转换数值字段，空字段保留为空值。

## check_bc_overfit.py

位置：`learning/scripts/check_bc_overfit.py`。

检查历史小样本 BC 过拟合实验及错位／乱序标签对照的产物与约束。

[查看代码原文](../../scripts/check_bc_overfit.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/bc_policy.py`、`learning/src/data_windows.py`、`learning/src/prediction_baselines.py`、`learning/src/train_bc.py`。

函数入口：

- `check`：检查给定条件并记录结果；失败时保留诊断提示。
- `read_loss`：读取过拟合实验的损失曲线，转换为逐行数值字典。

## check_diffusion_sampler.py

位置：`learning/scripts/check_diffusion_sampler.py`。

检查历史扩散采样器在不同噪声起点的重建误差，定位接近纯噪声时的采样退化。

[查看代码原文](../../scripts/check_diffusion_sampler.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/eval_wm.py`、`learning/src/wm_data.py`、`learning/src/world_model.py`。

函数入口：

- `one_step_err`：在指定扩散噪声起点下计算单步重建与复制基线误差。
- `main`：组织本文件执行流程：检查历史扩散采样器在不同噪声起点的重建误差，定位接近纯噪声时的采样退化。

## check_dual_view.py

位置：`learning/scripts/check_dual_view.py`。

检查双视角的真实示教、相机接线、联合损失与等学习率配方。禁止参数更新或启动仿真。

[查看代码原文](../../scripts/check_dual_view.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/instruction.py`、`learning/src/joint_optimizer.py`、`learning/scripts/prepare_fresh_stage_one.py`、`learning/src/route_one_flow.py`、`learning/scripts/route_one_holding_runner.py`、`learning/scripts/train_route_one.py`。

函数入口：

- `forbid`：任何正式训练、优化器更新、训练目录创建尝试都应让检查立即失败。
- `check_configs`：检查两个独立目录、共同训练条件与开训锁，拒绝不同学习率或默认 Muon 形状系数。
- `check_schedule`：仅计算调度器在 5000 个更新时刻的倍率，检查参数既不漏分也不重复。
- `check_camera_paths`：在相同任务、持物分数、目标和噪声下单独改变一路真实视觉，检验三个输出分支的依赖。
- `check_gradient`：在真实最长批次上仅求导，检查两路历史到动作的梯度、两路目标和视觉流的等权平均。
- `check_online`：用内存里的随机模型和两帧不同的测试图走过在线编码及规划，不连接仿真环境。
- `main`：阻止优化器更新，核对 53 条示教和两种配方，只在全部通过后写入无更新报告。

## check_features.py

位置：`learning/scripts/check_features.py`。

验证冻结视觉编码器、图像预处理、分批编码及真实特征缓存的一致性。

[查看代码原文](../../scripts/check_features.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/encode_features.py`。

函数入口：

- `check`：检查给定条件并记录结果；失败时保留诊断提示。
- `section`：执行一个编码检查分组，记录通过、未实现或异常并继续其他分组。
- `t_encoder`：检查视觉编码器的输出形状、权重冻结及评估模式。
- `t_preprocess`：检查图像尺寸变换、数值类型和通道标准化。
- `t_encode`：检查分批编码是否保持顺序、梯度关闭及批量大小约定。
- `t_real`：用真实示教帧核对缓存的帧数、特征维度与编码一致性。

## check_holding_conditioned_transformer.py

位置：`learning/scripts/check_holding_conditioned_transformer.py`。

核验新增持物输入兼容9000次主模型，覆盖目标／步数／联合流等价、梯度隔离和输入时间布局。

[查看代码原文](../../scripts/check_holding_conditioned_transformer.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/artifact_paths.py`、`learning/src/holding_conditioned_transformer.py`、`learning/src/instruction.py`、`learning/src/joint_transformer.py`。

函数入口：

- `HoldingConditionedChecks.setUpClass`：加载原权重到原模型和新接口，冻结随机测试输入以便逐值比较。
- `HoldingConditionedChecks.test_zero_projection_preserves_goal_and_steps`：新输入任意变化时，零初始化新增投影使历史、目标和步数输出与原9000模型逐值一致。
- `HoldingConditionedChecks.test_joint_flow_compatibility`：动作和未来视觉的联合流输出也兼容原权重，不仅检查目标头。
- `HoldingConditionedChecks.test_only_768_parameters_added`：新增参数仅为2到256的权重与偏置，原每帧令牌数量保持18。
- `HoldingConditionedChecks.test_judge_gradient_detached`：主模型可学习新增投影，但动作目标损失不能反向修改持物分数提供方。
- `HoldingConditionedChecks.test_invalid_holding_features_rejected`：错误长度、越界分数或非二值确定标记不能悄悄进入主模型。

## check_holding_contact.py

位置：`learning/scripts/check_holding_contact.py`。

核对接触证据的对象隔离、左右区分与接触方向，不训练模型或执行仿真。

[查看代码原文](../../scripts/check_holding_contact.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/holding_contact.py`。

函数入口：

- `ContactExtractionChecks.setUp`：构造目标、左右指垫和手指外侧的独立几何组。
- `ContactExtractionChecks.test_contact_order_does_not_change_result`：MuJoCo接触对调换前后顺序时，左右接触仍应相同。
- `ContactExtractionChecks.test_one_finger_is_not_bilateral`：仅左指垫碰碗时不能记录为双侧接触。
- `ContactExtractionChecks.test_other_object_does_not_count_as_target`：手指接触其他碗或桌子不能污染目标碗的证据。
- `ContactExtractionChecks.test_finger_body_is_distinct_from_pad`：整个手指外侧的接触与指垫接触分别保留，不互相冒充。
- `ContactExtractionChecks.test_empty_contacts_remain_false`：无目标接触的观测应完整保留为全假原始证据。
- `ContactExtractionChecks.test_bad_geometry_groups_are_rejected`：空目标或与手指重叠的配置必须报错，不能静默采错对象。

## check_holding_joint_data.py

位置：`learning/scripts/check_holding_joint_data.py`。

核验联合主模型新增持物历史与原目标／动作窗口对齐，验证标签范围不变和未来分数不泄漏。

[查看代码原文](../../scripts/check_holding_joint_data.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/finetune_route_one_holding.py`、`learning/src/holding_joint_data.py`、`learning/scripts/train_route_one.py`。

函数入口：

- `HoldingJointDataChecks.setUpClass`：加载原主模型采样器与冻结判断器分数，构造可比较的原／新批次。
- `HoldingJointDataChecks.test_original_data_unchanged`：训练／开发数量与全部原批次字段保持逐值相同，不偷偷改变目标或动作监督。
- `HoldingJointDataChecks.test_history_padding_and_certainty`：持物历史补齐与相机掩码一致，确定标记严格对应调用者提供的0.1／0.9示例门槛。
- `HoldingJointDataChecks.test_future_score_not_read`：改变当前窗口之后的分数，当前八帧持物输入必须完全不变。
- `HoldingJointDataChecks.test_pending_recipe_cannot_start_training`：待确认配置即使代码与数据都已备齐，也不能误触发正式开训。

## check_holding_judge.py

位置：`learning/scripts/check_holding_judge.py`。

检查独立判断器的因果标签、掌部接触、动作对齐、补齐掩码、参数量及训练开发隔离。

[查看代码原文](../../scripts/check_holding_judge.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/holding_data.py`、`learning/src/holding_judge.py`、`learning/src/holding_labels.py`、`learning/src/holding_observation.py`、`learning/src/wm_data.py`。

函数入口：

- `synthetic_evidence`：构造位置明确的接触片段，用于测试而不是额外训练数据。
- `HoldingJudgeChecks.test_positive_and_negative_need_three_past_frames`：明确正负标签都须累积过去三帧，不能在接触第一帧提前宣布。
- `HoldingJudgeChecks.test_palm_contact_is_not_empty`：左右指垫没碰但掌部仍碰碗时，应保留灰区而不是误贴未持物。
- `HoldingJudgeChecks.test_supported_bowl_is_gray`：双指触碰仍有桌面支撑时不强贴持物正例。
- `HoldingJudgeChecks.test_rotation_preserves_hand_local_relative_position`：手和碗一同转动但局部相对位置不变，不应被误判为三毫米滑动。
- `HoldingJudgeChecks.test_slip_is_gray`：超过三毫米的手局部相对变化即使有双指接触也不计正例损失。
- `HoldingJudgeChecks.test_label_does_not_see_future`：改变未来接触和位置，当前与过去的标签必须保持完全相同。
- `HoldingJudgeChecks.test_model_parameters`：包括偏置的参数总量须与用户确认的120289一致。
- `HoldingJudgeChecks.test_previous_action_alignment`：每帧拼接上一条已经执行的动作，最早帧不伪造上一动作。
- `HoldingJudgeChecks.test_padding_does_not_update_memory`：无效帧即使填极大数也不应影响有效三帧的输出。
- `HoldingJudgeChecks.test_explicit_thresholds`：拒判门槛必须由调用者给出，分数中间区域可明确表示不确定。
- `ActualDataChecks.setUpClass`：一次加载已批准缓存，整个测试过程不更新任何网络。
- `ActualDataChecks.test_split_and_full_observations`：所有原观测保留，整条示教不跨训练与开发分区。
- `ActualDataChecks.test_existing_window_matches`：起始补齐、完整历史和末帧输入均与现有主模型公共窗口标准化逐值相同。
- `ActualDataChecks.test_future_action_not_in_input`：改掉当前帧之后的所有动作，不允许改变当前判断输入。

## check_holding_observation.py

位置：`learning/scripts/check_holding_observation.py`。

核对独立持物观测接口隔离未来与真值输入，并确保复用视觉和主模型保持冻结。

[查看代码原文](../../scripts/check_holding_observation.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/holding_observation.py`。

函数入口：

- `HoldingObservationChecks.setUp`：构造现有接口尺寸的合成历史，仅用于代码检查。
- `HoldingObservationChecks.test_observation_is_detached`：复用特征与状态不向已有模型反传梯度。
- `HoldingObservationChecks.test_privileged_or_future_inputs_are_rejected`：严格命名接口拒绝物体坐标与未来目标，防止与离线标签混淆。
- `HoldingObservationChecks.test_bad_alignment_is_rejected`：过去动作数与八帧历史不对齐时不能静默补答案。
- `HoldingObservationChecks.test_current_observation_must_exist`：缺失当前帧时拒绝预测，后续不能误报仍拿着。
- `HoldingObservationChecks.test_freeze_protection`：冻结保护关闭复用模块的训练模式与参数梯度，不执行优化。

## check_holding_runtime.py

位置：`learning/scripts/check_holding_runtime.py`。

核验腕部持物判断器在线接口与原离线输入一致，覆盖逐步对齐、滚动缓存、冻结及缺失观测处理。

[查看代码原文](../../scripts/check_holding_runtime.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/holding_data.py`、`learning/src/holding_observation.py`、`learning/src/holding_runtime.py`、`learning/src/wm_data.py`。

函数入口：

- `CachedObserver.__init__`：保存原视觉特征和标准化，为冻结检查放入一个有参数的占位编码器。
- `CachedObserver.features`：按测试图像内帧号取同一帧缓存，记录实际编码次数，标准化八维实测状态。
- `HoldingRuntimeChecks.setUpClass`：读取一条既有示教的真实缓存与动作，不创建优化器或启动仿真。
- `HoldingRuntimeChecks.setUp`：每项检查重新建立小判断器及空历史，防止测试之间相互污染。
- `HoldingRuntimeChecks.append_frame`：把同一帧原机械臂和此前原动作按在线接口送入，图像仅携带测试帧索引。
- `HoldingRuntimeChecks.test_first_frame_padding`：只有一帧时掩码明确有效帧数量，七条不存在的过去动作全部补零。
- `HoldingRuntimeChecks.test_rolling_input_matches_offline`：经过多次短块检查和滚动淘汰后，最后八帧及七条动作与离线输入逐值一致。
- `HoldingRuntimeChecks.test_repeated_check_uses_cached_frames`：相同真实观测重复检查不会再次编码，也不会改变分数。
- `HoldingRuntimeChecks.test_sparse_or_missing_action_rejected`：跳过控制步或漏掉前动作均报错，不能把每八步一张图当成连续历史。
- `HoldingRuntimeChecks.test_privileged_input_rejected`：公开接口拒绝对象位置、接触或成功信息等额外输入。
- `HoldingRuntimeChecks.test_models_frozen_and_no_default_control_threshold`：主编码器与小判断器全部冻结；运行门槛未给定时不擅自输出空手确认。
- `HoldingRuntimeChecks.test_normalizer_mismatch_rejected`：机械臂或视觉标准化不同则拒绝接入，防止新主模型错用小判断器尺度。
- `HoldingRuntimeChecks.test_reset_and_image_direction`：新回合清空历史，腕部图像沿用180度方向约定且只读取相机键。
- `HoldingRuntimeChecks.test_threshold_configuration_validated`：正式门槛必须显式给出且区间不重叠，测试数值不部署到控制器。

## check_recovery_execution.py

位置：`learning/scripts/check_recovery_execution.py`。

核验恢复接管时的双相机真实历史、因果持物分数与首个计划；只重放既有前缀，不执行新策略动作。

[查看代码原文](../../scripts/check_recovery_execution.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/src/holding_data.py`、`learning/src/instruction.py`、`learning/scripts/prepare_holding_wrist_features.py`、`learning/scripts/prepare_recovery_training.py`、`learning/scripts/route_one_holding_runner.py`。

函数入口：

- `check`：用锁定的首个开发现场核对历史与在线概率，保持仿真接管状态和所有权重不变。
- `main`：完成一次恢复接管接口检查，不执行模型恢复回合或训练。

## check_recovery_teacher.py

位置：`learning/scripts/check_recovery_teacher.py`。

核对补抓老师的位姿缩放、原生旋转约定、时间对齐及错误动作屏蔽；不运行仿真或训练。

[查看代码原文](../../scripts/check_recovery_teacher.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/reactive_recovery_teacher.py`、`learning/src/recovery_teacher.py`。

函数入口：

- `TeacherChecks.setUp`：使用当前原生OSC的对称范围，不改变仿真参数。
- `TeacherChecks.test_native_roundtrip_and_clip`：反解与原生缩放互逆，过大的目标仍限制在原输入界内。
- `TeacherChecks.test_goal_rotation_is_world_left_multiplication`：非零旋转左乘当前姿态，零旋转保留前一目标而不是执行后姿态。
- `TeacherChecks.test_pose_action_returns_native_increment`：当前姿态下的绝对目标可还原成同一六维增量，末端保持时没有平移积累。
- `TeacherChecks.test_transplant_endpoints_and_alignment`：拿起前使用碗偏移，最终松爪时完整换到盘偏移，动作长度不改变。
- `TeacherChecks.test_failed_prefix_and_rejected_episode_never_supervised`：通过样片也不监督历史；未通过样片连老师动作也不监督。
- `TeacherChecks.test_learner_whitelist_and_time_alignment`：输出只含两个相机、机械臂、动作和掩码，动作不能与末帧错配。
- `TeacherChecks.test_connection_includes_endpoint_not_start`：连接段按示教速度插值，首帧确实向目标移动，末帧到目标。
- `ReactiveTeacherChecks.test_old_saved_failures_expose_transport_without_hold`：原三例在没有拿稳证据时进入过搬运，这正是修复要阻断的调用位置。
- `ReactiveTeacherChecks.test_guard_requires_confirmed_actual_hold`：空手和证据不足都不能取得搬运许可，不能靠参考时间放行。
- `ReactiveTeacherChecks.test_guard_blocks_empty_closed_transport_but_allows_release`：确认持物后再丢失也应阻断搬运；已放盘或开爪后的空手属于正常释放。
- `ReactiveTeacherChecks.test_relative_grasp_geometry_survives_object_rotation`：碗的位置和朝向改变后，手相对碗的抓取几何仍与参考一致。
- `ReactiveTeacherChecks.test_transport_handoff_keeps_actual_held_pose`：轻抬后搬运从真实拿稳位姿接续，末端不能突然跳回较低参考高度。
- `ReactiveTeacherChecks.test_live_goal_reads_latest_pose_on_each_call`：第二次读取更新后的碗位置会改变目标，而不是复用接管时缓存。

## check_recovery_training.py

位置：`learning/scripts/check_recovery_training.py`。

核对补抓数据接入、掩码、因果持物输入与真实最大批次反向；不执行优化器更新或启动仿真。

[查看代码原文](../../scripts/check_recovery_training.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/finetune_route_one_holding.py`、`learning/src/holding_conditioned_transformer.py`、`learning/src/holding_data.py`、`learning/src/holding_runtime.py`、`learning/src/recovery_joint_data.py`、`learning/src/route_one_flow.py`、`learning/scripts/run_grasp_policy_pilot.py`。

函数入口：

- `reject_bad_masks`：用最小反例确认旧错误动作不能冒充监督，同时检查老师尾段遗漏会被拦住。
- `compare_mixed_batches`：逐项比较混合批次与各原采样器，涵盖重复乱序索引及不同未来长度的补零。
- `compare_runtime_scores`：以在线连续真实历史复算首、八帧、接管和末帧分数，排查批量编码的时间泄漏与对齐错误。
- `check`：准备配置可读但不可开训；检查真实输入、完整标签和无参数更新的反向计算。
- `main`：把检查结果保存为报告，明确没有权重更新、正式训练或关机行为。

## check_rope2d_muon.py

位置：`learning/scripts/check_rope2d_muon.py`。

在不执行原生优化器更新的前提下核验2D RoPE、Muon分组、AMP协调与旧9000模型兼容。

[查看代码原文](../../scripts/check_rope2d_muon.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/artifact_paths.py`、`learning/src/holding_conditioned_transformer.py`、`learning/src/instruction.py`、`learning/src/joint_optimizer.py`、`learning/src/joint_transformer.py`、`learning/src/rotary_spatial.py`、`learning/src/route_one_flow.py`、`learning/scripts/train_route_one.py`。

函数入口：

- `file_hash`：读取已有文件的SHA-256，不保存或改写任何模型权重。
- `model_hash`：为内存模型参数和缓冲计算摘要，确认前后向与接口检查没有修改权重。
- `synthetic_batch`：生成仅供接口测试的合成历史、文本与未来标签；不读取训练／验证／测试轨迹。
- `check_rotation_math`：验证空间相对位移、不改变范数、横纵轴独立及非视觉令牌恒等变换。
- `check_attention_masks`：以零旋转对照原生注意力，验证QKV布局、布尔／浮点掩码及文本掩码方向。
- `check_model_paths`：运行全部输出路径与反向，检查三处空间布局、变长补齐及主模型权重前后相同。
- `check_holding_path`：确认持物接入也使用同一空间布局，零投影与原路线一等价且判断器输入梯度仍被截断。
- `check_legacy_checkpoint`：按旧快照严格加载9000权重，并与改动前Git源码逐值比较历史、目标、步数和联合流。
- `check_optimizer`：核对分组、真实工厂、调度、状态恢复和AMP整批跳过；原生step均被禁止或模拟。
- `check_muon_kernel`：仅调用Muon内部正交化数学核检查本机dtype支持，不向任何参数施加更新。
- `forbid_native_step`：一旦验证误入原生参数更新就立刻报错，防止把结构检查变成训练。
- `main`：执行无训练验证并保存报告；全部现有基线与判断器文件前后摘要必须一致。

## check_route_one_complete_execution.py

位置：`learning/scripts/check_route_one_complete_execution.py`。

核对完整任务验收接入真实闭环入口：环境放盘不截断、实际松爪撤离才结束、旧评估仍可复现。

[查看代码原文](../../scripts/check_route_one_complete_execution.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/src/route_one_subgoals.py`。

函数入口：

- `CompleteExecutionChecks.setUp`：构造第5步环境放盘、第7步实际松爪、第12步确认撤离的合成观测。
- `CompleteExecutionChecks.execute`：把合成环境和相机接口接到正式run_episode，返回完整执行记录。
- `CompleteExecutionChecks.test_observation_hook_sees_every_actual_step`：控制器每八步检查，但新增相机回调仍逐真实控制步收到同帧观测与此前实际动作。
- `CompleteExecutionChecks.test_continuous_check_accumulates_across_two_step_chunks`：连续两步短块仍能累计八步证据；旧分段检测在同样动作下始终无法凑够三帧。
- `CompleteExecutionChecks.test_detected_failure_discards_remaining_chunk`：满八步后发现失跟，下一计划在第八步重算，旧块后八步不再直接执行。
- `CompleteExecutionChecks.test_opening_does_not_trigger_closed_grasp_alarm`：手上抬但正在开爪时，不满足原连续合爪判据，不能直接报该类失跟。
- `CompleteExecutionChecks.test_written_evidence_is_readable_json`：逐回合证据落盘后必须可读取，避免把字符串换行转义写到JSON正文末尾。
- `CompleteExecutionChecks.test_legacy_stops_at_environment_success`：不传新判据时，历史入口仍在第5步环境成功结束。
- `CompleteExecutionChecks.test_complete_mode_continues_until_withdrawal`：正式闭环跨过首次环境成功，保留真正松爪和撤离动作。
- `CompleteExecutionChecks.test_command_without_actual_opening_is_not_complete`：只有开爪命令、指间距没有打开，执行到上限仍判未完成。
- `CompleteExecutionChecks.test_later_bowl_motion_prevents_withdrawal_completion`：松爪后碗偏移超过已确认容差，不能把后来的抬手误报完整成功。
- `CompleteExecutionChecks.test_support_loss_prevents_completion`：放盘条件在松爪后丢失时，不允许宣布撤离完成。

## check_route_one_release_subgoals.py

位置：`learning/scripts/check_route_one_release_subgoals.py`。

验证实际松爪与安全撤离关键点，防止命令、物体移动或短尾段伪造完成。

[查看代码原文](../../scripts/check_route_one_release_subgoals.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/prepare_route_one_subgoals.py`、`learning/src/route_one_subgoals.py`。

函数入口：

- `ReleaseGoalChecks.setUp`：读取用户确认参数，构造能分别完成两项技能的确定性数组。
- `ReleaseGoalChecks.select`：把测试数组接到与真实标注相同的纯数值选择接口。
- `ReleaseGoalChecks.frames_for`：从结果中读取某类技能的帧号，保持断言易读。
- `ReleaseGoalChecks.test_separate_confirmed_targets`：三帧实际开度先确认松爪，再由手自身撤离确认第二个目标。
- `ReleaseGoalChecks.test_open_command_is_not_actual_opening`：虽然发出开爪命令，实际开度不足时两项技能都不能标完成。
- `ReleaseGoalChecks.test_unsupported_bowl_is_not_released_goal`：夹爪张开但碗没有盘内支撑证据，不把它标为有效放盘松爪。
- `ReleaseGoalChecks.test_bowl_motion_cannot_replace_hand_motion`：手未移动而物体位置改变时，手碗距离增加不能冒充撤手。
- `ReleaseGoalChecks.test_bowl_motion_after_release_blocks_withdrawal`：松爪确认后碗漂移超过已定容差时，不宣布稳定撤离。
- `ReleaseGoalChecks.test_lost_support_after_release_blocks_withdrawal`：松爪到撤手之间曾丢失盘内支撑，后面不能仅靠三帧恢复掩盖这次偏离。
- `ReleaseGoalChecks.test_reclose_ends_open_segment`：再次合爪之后的手移动，不归入前一次开爪段的撤离。
- `ReleaseGoalChecks.test_initial_opening_is_not_a_release`：任务开始时本来就张开的夹爪，不作为抓取之后的松爪技能。
- `ReleaseGoalChecks.test_short_tail_does_not_invent_a_goal`：两帧开爪后观测不足以满足已定三帧确认，不伪造关键点。
- `ReleaseGoalChecks.test_simultaneous_skills_share_the_real_frame`：同帧完成两项技能时合并原因，避免重复帧或人为延迟目标。
- `ReleaseGoalChecks.test_later_bowl_motion_rejects_only_withdrawal`：后续已知碗又移动时撤销撤离完成，仍保留真实松爪目标。
- `ReleaseGoalChecks.test_later_lost_support_rejects_withdrawal`：确认之后回放还会失去盘内支撑时，不标最终安全撤离。
- `ReleaseGoalChecks.test_tail_check_keeps_the_release_reference`：不能在撤离帧重置碗参考位置，把两段小漂移掩盖成始终稳定。
- `ReleaseGoalChecks.test_invalid_criteria_are_rejected`：数值必须合法，不能默默以不明确的确认窗生成标签。
- `ReleaseGoalChecks.test_real_label_interface_keeps_every_action`：加入两个目标后，真实回放读取入口仍覆盖全部有效动作。

## check_route_one_subgoal_coverage.py

位置：`learning/scripts/check_route_one_subgoal_coverage.py`。

检查完整示教的目标索引，防止环境成功后丢失松爪和撤手动作。

[查看代码原文](../../scripts/check_route_one_subgoal_coverage.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/prepare_route_one_subgoals.py`、`learning/src/route_one_subgoals.py`。

函数入口：

- `CompleteDemonstrationCoverage.setUp`：读取现有选帧参数，为每个检查建立独立的临时回放目录。
- `CompleteDemonstrationCoverage.write_replay`：写入包含先合爪后张开的合成序列，返回真实标签入口所需的元信息。
- `CompleteDemonstrationCoverage.test_success_does_not_cut_release_tail`：成功帧早于松爪时，后续每个动作仍有监督样本和执行后目标。
- `CompleteDemonstrationCoverage.test_midpoint_is_retained`：补齐尾段时，原有环境成功关键帧继续作为中间分段目标。
- `CompleteDemonstrationCoverage.test_success_from_first_frame_keeps_actions`：起点已满足环境条件时，完整回放中的实际动作也不能全部消失。
- `CompleteDemonstrationCoverage.test_last_frame_goal_is_not_duplicated`：环境成功恰好在末帧时，只保留一个该帧目标并标明示教结束。
- `CompleteDemonstrationCoverage.test_unsuccessful_replay_is_still_rejected`：完整覆盖不会放宽已批准清单对回放末帧成功的要求。

## check_splits.py

位置：`learning/scripts/check_splits.py`。

检查训练、验证和测试回合互斥、窗口边界及统计量只来自训练分区。

[查看代码原文](../../scripts/check_splits.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/data_windows.py`。

函数入口：

- `check`：检查给定条件并记录结果；失败时保留诊断提示。
- `parts_of`：把按任务保存的划分合并为训练、验证和测试回合集合。
- `disjoint_and_complete`：核对各分区互不重叠，且合并后覆盖原有全部回合。

## check_wm.py

位置：`learning/scripts/check_wm.py`。

检查历史 WM v1 的因果掩码、窗口、教师强制、各输出头及损失接口。

[查看代码原文](../../scripts/check_wm.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/wm_data.py`、`learning/src/world_model.py`。

函数入口：

- `check`：检查给定条件并记录结果；失败时保留诊断提示。
- `main`：组织本文件执行流程：检查历史 WM v1 的因果掩码、窗口、教师强制、各输出头及损失接口。

## check_wm_resume.py

位置：`learning/scripts/check_wm_resume.py`。

对比历史世界模型连续训练与暂停续训，检查参数和曲线是否一致。

[查看代码原文](../../scripts/check_wm_resume.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

函数入口：

- `run`：在指定独立监视目录启动续训检查命令，并传入确定性环境设置。
- `max_diff`：返回两份模型状态逐参数的最大绝对差。
- `curve`：读取 CSV 曲线的列名和数据行。
- `check`：检查给定条件并记录结果；失败时保留诊断提示。
- `main`：组织本文件执行流程：对比历史世界模型连续训练与暂停续训，检查参数和曲线是否一致。

## compare_render.py

位置：`learning/scripts/compare_render.py`。

从相同仿真状态比较 CPU、GPU 和示教图像，输出画面差异与拼图，辅助检查视觉输入。

[查看代码原文](../../scripts/compare_render.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

## diag_diffusion_rollout.py

位置：`learning/scripts/diag_diffusion_rollout.py`。

诊断历史扩散动力学的教师强制与滚动误差，区分采样问题和误差累积。

[查看代码原文](../../scripts/diag_diffusion_rollout.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/eval_wm.py`、`learning/src/wm_data.py`、`learning/src/world_model.py`。

函数入口：

- `rollout`：给定动作滚 K 步。n_avg > 1：每一步采样 n_avg 次取平均再接着当输入。tf_feats/tf_states 给出时：每一步把输入换成真实的（教师强制）。
- `main`：组织本文件执行流程：诊断历史扩散动力学的教师强制与滚动误差，区分采样问题和误差累积。
- `ddim_from`：从指定噪声层级启动历史 DDIM 采样，保持条件及随机流可对照。
- `extra`：补充对比动力学误差与动作条件，读取既有缓存及权重后输出诊断。

## diagnose_closed_loop_failures.py

位置：`learning/scripts/diagnose_closed_loop_failures.py`。

为历史 BC 闭环失败分类，记录接近、抓取和搬运阶段的真实位置与接触证据。

[查看代码原文](../../scripts/diagnose_closed_loop_failures.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/closed_loop.py`、`learning/scripts/eval_bc_closed_loop.py`。

函数入口：

- `classify`：根据碗、手和其他物体的真实轨迹，为既有 BC 回合标注失败阶段。
- `main`：组织本文件执行流程：为历史 BC 闭环失败分类，记录接近、抓取和搬运阶段的真实位置与接触证据。

## diagnose_fresh_stage_one.py

位置：`learning/scripts/diagnose_fresh_stage_one.py`。

只读核验首轮新架构退步：检查已执行动作、保存状态，并从原观测重放抓取前计划；禁止更新权重或新建仿真。

[查看代码原文](../../scripts/diagnose_fresh_stage_one.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/closed_loop.py`、`learning/src/instruction.py`、`learning/scripts/route_one_holding_runner.py`、`learning/src/route_one_subgoals.py`。

函数入口：

- `digest`：计算原文件摘要，用于证明排查前后没有改写权重和正式配方。
- `forbidden_action`：拦截优化器更新和仿真环境创建，避免诊断意外变成训练或新回合。
- `audit_actions`：逐个核对已有回合实际动作等于该计划已执行前缀，统计合爪到松爪的实际切换。
- `inspect_saved_training`：比较既有新旧快照与曲线，核验数据身份、原生优化器实际状态及动作生成的拟合差距。
- `grasp_contact_evidence`：读取已保存的同起点接触证据，指出具体没抓到与已抓到的过程，不定义新控制阈值。
- `compare_zero_position_layer`：用抓取前真实层输入，把旋转置零，与同权重原生解码层比较完整残差和归一化路径。
- `verify_recorded_wrist_prefix`：只从保存的真实腕部图像和机械臂历史重算小判断器，核对当时传给主模型的分数。
- `replay_through_grasp_evidence`：重放至同起点成功轨迹首次持物的既有时刻，两份候选使用原输入和原seed7随机流。
- `main`：只运行固定既有证据的确定性核验；任一计划不一致则报错，保留不通过结果供排查。

## download_assets.py

位置：`learning/scripts/download_assets.py`。

按固定数据版本下载目标任务所需的示教表和视频，并校验下载内容。

[查看代码原文](../../scripts/download_assets.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

函数入口：

- `sha256`：分块读取文件并计算 SHA-256，校验下载文件完整性。

## fetch_meta.py

位置：`learning/scripts/fetch_meta.py`。

按固定数据版本下载示教元数据，列出目标任务的回合信息，避免提前下载全部视频。

[查看代码原文](../../scripts/fetch_meta.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

## gl_probe.py

位置：`learning/scripts/gl_probe.py`。

用最小 MuJoCo 场景检查 OpenGL 渲染器和渲染速度，辅助隔离 WSL 图形后端问题。

[查看代码原文](../../scripts/gl_probe.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

## make_splits.py

位置：`learning/scripts/make_splits.py`。

生成冻结的按回合数据划分及训练统计量，供后续特征与模型实验复用。

[查看代码原文](../../scripts/make_splits.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/data_windows.py`。

## preflight_route_one_holding.py

位置：`learning/scripts/preflight_route_one_holding.py`。

对已确认的持物接入微调做一次最大长度批次的显存／反向检查，不执行优化器更新或改写模型。

[查看代码原文](../../scripts/preflight_route_one_holding.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/finetune_route_one_holding.py`、`learning/src/holding_conditioned_transformer.py`、`learning/src/holding_data.py`、`learning/src/route_one_flow.py`。

函数入口：

- `check`：使用真实训练窗口中最长的32个样本检查显存、损失和新增投影梯度，保持所有权重文件不变。
- `main`：读取正式配置，完成一次检查并退出，不启动正式训练或关机。

## prepare_fresh_stage_one.py

位置：`learning/scripts/prepare_fresh_stage_one.py`。

准备新架构第一阶段正常示教训练，核对随机初始化与真实批次；不执行优化器更新。

[查看代码原文](../../scripts/prepare_fresh_stage_one.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/joint_optimizer.py`、`learning/src/route_one_flow.py`、`learning/scripts/route_one_holding_runner.py`、`learning/scripts/train_route_one.py`。

被这些项目模块导入：`learning/scripts/check_dual_view.py`。

函数入口：

- `model_digest`：计算随机主模型的参数摘要，证明预检前后没有发生权重更新。
- `forbidden_update`：任何误入训练参数更新或主模型旧状态加载的调用均立即中止。
- `check_guardrails`：确认待审配方不能开训，且第一阶段拒绝旧权重和恢复数据混入。
- `prepare`：加载43／10正常示教、创建随机主模型、检查最大候选批次反向和Muon数学核。
- `main`：仅执行待审配方的无更新输入准备，输出报告而不创建正式训练运行。

## prepare_recovery_evaluation.py

位置：`learning/scripts/prepare_recovery_evaluation.py`。

只读生成恢复开发／测试候选清单，核对初始场景隔离；不运行仿真、筛选模型结果或启动训练。

[查看代码原文](../../scripts/prepare_recovery_evaluation.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/holding_data.py`、`learning/scripts/prepare_recovery_training.py`。

函数入口：

- `inventory`：按旧D4分区与初始摆放分组准备候选；资格仍待按已批准物理规则重放确认。
- `main`：仅保存候选范围与待确认的确定性筛选约定，不执行接触核验或模型闭环。

## probe_object_position.py

位置：`learning/scripts/probe_object_position.py`。

训练线性位置探针，检查冻结视觉特征中能否读出碗的位置；物体坐标仅作诊断标签。

[查看代码原文](../../scripts/probe_object_position.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/src/encode_features.py`。

被这些项目模块导入：`learning/scripts/run_finetune_layer4.py`。

函数入口：

- `generate`：在既有配置的仿真状态中采样画面与物体位置，仅制作诊断数据。
- `encode`：用冻结 ResNet18 提取池化或空间特征，供位置探针比较。
- `ridge_fit_predict`：岭回归（截距不惩罚）；特征维度大于样本数时用对偶形式解，省内存。
- `probe`：由训练分区拟合视觉到物体位置的岭回归，再预测留出样本。
- `summarize`：把位置误差转换为厘米并汇总逐轴和水平面指标。
- `main`：组织本文件执行流程：训练线性位置探针，检查冻结视觉特征中能否读出碗的位置；物体坐标仅作诊断标签。

## qualify_recovery_evaluation.py

位置：`learning/scripts/qualify_recovery_evaluation.py`。

按用户已确认范围补接触核验恢复评估现场，固定案例并保存双相机真实历史；不生成老师动作或训练标签。

[查看代码原文](../../scripts/qualify_recovery_evaluation.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/audit_recovery_expansion.py`、`learning/src/closed_loop.py`、`learning/scripts/collect_holding_contacts.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/src/holding_data.py`、`learning/src/holding_labels.py`、`learning/scripts/route_one_holding_runner.py`。

函数入口：

- `read_candidates`：读取事先公开的140分支范围，禁止扩入训练区、新扰动或未确认摆放。
- `combined_physical`：合并旧真实示教前缀和原失败分支，保留实际动作及全部物理帧，不合成新动作。
- `inspect`：先按旧物理记录筛线索，再精确重放与核对接触；不观察新策略表现。
- `select_cases`：按确认的原episode、文件名、帧号顺序，每摆放每失败类型仅取第一条合格现场。
- `capture_histories`：只执行原前缀到已锁定失败帧，保存完整两路真实历史；不执行任何待测策略动作。
- `qualify`：依据已确认配方核验全部候选并锁定现场；某任务缺开发案例时不伪造通过。
- `main`：只执行获准的旧动作核验与历史录制，不启动模型训练或策略恢复测试。

## right_finger_review.html

位置：`learning/scripts/right_finger_review.html`。

本地抓取取证模板。由 audit_right_finger.py 嵌入已核对的固定相机、腕部相机和接触证据。

[查看代码原文](../../scripts/right_finger_review.html)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

## summarize_optimizer_control.py

位置：`learning/scripts/summarize_optimizer_control.py`。

只读对照 2D RoPE 下两套优化器前 5000 次的训练和留出曲线，核实配方、终点和权重身份。

[查看代码原文](../../scripts/summarize_optimizer_control.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

函数入口：

- `digest`：按文件内容校验权重和配置，仅读取本地已有产物。
- `read_json`：解析监视器和启动器生成的单份本地记录。
- `load_log`：读取前十个相同更新时刻，排除多记、漏记或验证日程错位。
- `read_checkpoint`：在 CPU 上打开本机已知训练入口保存的快照，不构造模型或优化器。
- `verify`：校验独立运行的更新数、学习率、输入清单、参数更新、暂停原因及原主模型完整性。
- `style`：选择可用中文字体和报告图面配色，数值全部读取本次保存的文件。
- `draw_losses`：分别画训练与留出误差，横轴只画联合阶段实际存在的六个验证点。
- `main`：在检查点已按计划暂停后导出曲线和核验摘要，绝不触发续训或仿真。

## verify_episode_video.py

位置：`learning/scripts/verify_episode_video.py`。

下载并解码指定示教的两路视频，核对回合帧数并输出预览图。

[查看代码原文](../../scripts/verify_episode_video.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

## verify_recovery_expansion.py

位置：`learning/scripts/verify_recovery_expansion.py`。

合并两个任务的补抓采集结果，按原物理规则逐条独立核验并输出单独训练教材清单；不训练。

[查看代码原文](../../scripts/verify_recovery_expansion.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

直接依赖：`learning/scripts/collect_holding_contacts.py`、`learning/scripts/collect_recovery_expansion.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/src/holding_labels.py`、`learning/src/route_one_subgoals.py`。

被这些项目模块导入：`learning/scripts/retest_recovery_teacher.py`。

函数入口：

- `load_physical`：读取审计数组用于重算，不使用汇总里的通过标记代替证据。
- `verify_record`：重算接触持物、实际松爪撤离及监督掩码，核对完整前段不会变成正确标签。
- `main`：合并固定两任务完整结果，核验所有通过和失败录制，再输出独立可追溯清单。

## view_live.py

位置：`learning/scripts/view_live.py`。

在 WSL 图形窗口中逐步重放示教动作，供人工检查机械臂和物体运动。

[查看代码原文](../../scripts/view_live.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

## view_tasks.py

位置：`learning/scripts/view_tasks.py`。

生成目标任务的官方初始状态图和双视角示教视频，方便人工查看任务。

[查看代码原文](../../scripts/view_tasks.py)

保留原因：仍可用于上述专项检查；按需运行，未加入当前训练队列。

函数入口：

- `label`：在任务图像顶部绘制可读标签，返回带标注的图像。
