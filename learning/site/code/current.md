# 当前路线一与公共依赖

[返回代码导览](overview.md)

这里包含当前联合生成训练、目标标签制作、反馈执行及其公共依赖。文件名中的 route_three、route-3 是早期命名，当前对应路线一，不表示另开了第三条训练路线。

## build_holding_judge_report.py

位置：`learning/scripts/build_holding_judge_report.py`。

汇总固定／腕部持物判断器已完成结果、误判区间与实际检查点，更新学习报告和Windows查阅材料。

[查看代码原文](../../scripts/build_holding_judge_report.py)

函数入口：

- `read_json`：读取已经完成并落盘的结果，不启动任何模型或模拟。
- `read_csv`：按原观测顺序读取逐帧离线分数。
- `error_intervals`：列出明确没拿着却以至少0.9分报拿着的连续区间，避免总平均掩盖长时间误判。
- `analyze_challenge`：核对全部十回合，并在实际控制器检查帧另外计数；只读统计不改变重算动作。
- `descriptive_training_labels`：只描述既有负例是否处于合爪命令后，不借此修改标签或加入新的判断阈值。
- `metric_table`：用相同分母并排呈现训练、开发与挑战，明确0.1／0.9只是离线示例。
- `plot_camera_scores`：把原两个失败回合的双视角分数画在同一时间轴，显示所有原帧而非挑选片段。
- `main`：从实际结果生成完整报告；腕部尚未完成时保留进行中状态，完成后再形成同条件对照。

## collect_holding_challenge.py

位置：`learning/scripts/collect_holding_challenge.py`。

仅重放既有9000次10个执行回合补接触；不重跑策略、不读取13000权重、不训练或更改动作。

[查看代码原文](../../scripts/collect_holding_challenge.py)

直接依赖：`learning/src/closed_loop.py`、`learning/scripts/collect_holding_contacts.py`、`learning/src/holding_data.py`、`learning/src/run_monitor.py`。

函数入口：

- `replay_saved_trace`：按保存的每条实际动作重放，精确核对状态与位置，保留原回合全部长度和原图像。
- `main`：严格处理已保存的两个任务各五回合，记录原始接触，不用本回合挑判断器权重。

## collect_holding_contacts.py

位置：`learning/scripts/collect_holding_contacts.py`。

按原动作完整重放既有43条训练与10条验证示教，逐帧补采手指接触；不标持物类别、不生成策略动作或训练模型。

[查看代码原文](../../scripts/collect_holding_contacts.py)

直接依赖：`learning/src/closed_loop.py`、`learning/src/holding_contact.py`、`learning/src/run_monitor.py`。

被这些项目模块导入：`learning/scripts/audit_recovery_expansion.py`、`learning/scripts/collect_holding_challenge.py`、`learning/scripts/collect_holding_wrist_views.py`、`learning/scripts/collect_recovery_expansion.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/prepare_holding_labels.py`、`learning/scripts/qualify_recovery_evaluation.py`、`learning/scripts/render_recovery_expansion.py`、`learning/scripts/retest_recovery_teacher.py`、`learning/scripts/verify_recovery_expansion.py`。

函数入口：

- `file_digest`：流式计算源录制摘要，不把相机数组全部解压或改写。
- `read_rows`：读取既有清单，保留训练与验证分区。
- `write_json`：原子保存协议、进度或证据说明，避免半份文件被监视网站读取。
- `replay_origins`：从历史采集记录恢复原初始状态和布局种子，拒绝同一示教起点不一致。
- `build_contact_groups`：取得实际模型的左右指垫、全手指与目标碗几何组；不猜测接触对象。
- `frame_contacts`：采一帧所有目标接触及左右布尔证据，交叉核对仿真库默认双侧指垫查询。
- `compare_frame`：逐位核对八维机械臂、全部物体位置及环境标记；任一错位都隔离，不贴接触证据。
- `collect_replay`：执行原示教全部动作并保存逐观测证据；成功后也继续到原示教末帧。
- `main`：只处理已批准53条原示教，记录原始接触、逐帧对齐和分区汇总，不实例化神经网络。

## collect_holding_wrist_views.py

位置：`learning/scripts/collect_holding_wrist_views.py`。

按原53条示教和9000次10回合的保存动作补采腕部相机，逐帧核对物理轨迹，只改变观察视角。

[查看代码原文](../../scripts/collect_holding_wrist_views.py)

直接依赖：`learning/src/closed_loop.py`、`learning/scripts/collect_holding_contacts.py`、`learning/src/holding_data.py`、`learning/src/run_monitor.py`。

函数入口：

- `make_wrist_env`：创建与原任务一致的环境，仅将渲染相机从agentview改成robot0_eye_in_hand。
- `angle_preview`：在Windows保存同一轨迹三时刻的固定／腕部视角对照，供人工核对画面方向与遮挡。
- `replay_one`：完整执行一条原动作序列，只要机械臂、物体或环境标记错位就报错，绝不放宽容差。
- `replay_task`：每任务独立进程与随机状态，两个任务并行补采；并行数不改变数据或实验配方。
- `approved_records`：列出原53示教和已有10回合，不新增起点、扰动、动作或持物标签。
- `main`：启动单次固定范围的腕部补采，并为原挑战接触建立不改真值的腕部图像引用。

## collect_recovery_expansion.py

位置：`learning/scripts/collect_recovery_expansion.py`。

对用户批准的73分支审计结果逐个采集补抓老师动作；只扩充教材，不训练或新造扰动。

[查看代码原文](../../scripts/collect_recovery_expansion.py)

直接依赖：`learning/scripts/collect_holding_contacts.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/route_one_holding_runner.py`、`learning/src/run_monitor.py`。

被这些项目模块导入：`learning/scripts/render_recovery_expansion.py`、`learning/scripts/verify_recovery_expansion.py`。

函数入口：

- `case_identifier`：用原失败分支构成稳定编号，保证同分支多帧不重复算多条示教。
- `load_audit`：核对完整73分支审计及源摘要，只有已确认空手的训练区现场能接管。
- `pilot_map`：读取原两条通过样片并验证摘要；仅引用原文件，不重复执行或计成新增。
- `augment_summary`：为采集结果附加来源与失败类型；这些信息属于审计，不喂给模型。
- `manifest_rows`：仅列通过样片作候选训练清单，失败原始记录仍在汇总中保留。
- `write_manifest`：写独立候选教材清单，不改原43／10的正式训练入口。
- `main`：每个合格新现场只执行一次既有老师，完整保存通过与未通过记录并保持主权重冻结。

## collect_recovery_teacher_pilot.py

位置：`learning/scripts/collect_recovery_teacher_pilot.py`。

为任务34、38各验证一条自动补抓老师样片，完整保存双相机、接触取证和监督掩码。

[查看代码原文](../../scripts/collect_recovery_teacher_pilot.py)

直接依赖：`learning/src/closed_loop.py`、`learning/scripts/collect_holding_contacts.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/src/holding_labels.py`、`learning/src/recovery_teacher.py`、`learning/scripts/route_one_holding_runner.py`、`learning/src/route_one_subgoals.py`、`learning/src/run_monitor.py`。

被这些项目模块导入：`learning/scripts/audit_recovery_expansion.py`、`learning/scripts/check_recovery_execution.py`、`learning/scripts/collect_recovery_expansion.py`、`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/qualify_recovery_evaluation.py`、`learning/scripts/retest_recovery_teacher.py`、`learning/scripts/verify_recovery_expansion.py`。

函数入口：

- `EvidenceRecorder.__init__`：建立真实几何组并录第0观测；不输出或执行动作。
- `EvidenceRecorder.append_observation`：记录执行后观测及同帧原始接触；第0帧没有前动作。
- `EvidenceRecorder.act`：执行一条有限七维动作并记录其来源；每条动作恰好对应一个后观测。
- `EvidenceRecorder.audit_arrays`：组装离线物理真值；此字典不作为模型观测输入。
- `EvidenceRecorder.geometry_metadata`：保存接触编号分组，确保能按掌部、左右手指和碗重算标签。
- `EvidenceRecorder.holding_labels`：复用用户已批准的三帧接触和手局部相对稳定规则。
- `EvidenceRecorder.release_selection`：复用真实开爪、放盘、稳定碗与撤离规则，核对整段已录制后续。
- `origin_row`：确认失败来自训练区自然控制，且初始状态没有落入旧验证／测试／挑战。
- `restore_context`：准确重放原示教前缀及旧失败段；可注入增加审计字段的录制器，默认行为保持不变。
- `template_data`：读取完整成功动作与既有持物标签，不从失败／扰动动作学习老师动作。
- `follow_pose`：依据当前真实末端位姿计算一条老师动作；物体真值不打包进模型输入。
- `connect_pose`：以成功示教速度插值连接目标，每一步用实际末端位置反馈追踪。
- `run_teacher`：从明确空手现场接管，移植完整成功轨迹，保留松爪后尾段并按原三帧继续观察。
- `finish_case`：验收整条样片，分文件保存候选观测与真值审计；失败老师动作也不监督。
- `verify_frozen_weights`：只读核对原9000基线与腕部判断器摘要，避免采集误改已有权重。
- `main`：按固定两例清单各运行一次老师，不重试扩样，保存协议、失败和完整录像原始数据。

## encode_wm_features.py

位置：`learning/scripts/encode_wm_features.py`。

编码 D4 回放的空间视觉网格并拟合训练集 PCA，缓存当前模型复用的空间特征。

[查看代码原文](../../scripts/encode_wm_features.py)

直接依赖：`learning/src/encode_features.py`。

函数入口：

- `demo_list`：(任务, 划分, 示教, 初始状态, 摆放种子) —— 来自 D4 清单。
- `Files.__init__`：保存待编码回放文件列表。
- `stage_encode`：去掉视觉编码器全局池化，分批缓存每帧的空间网格。
- `load_cells`：读取指定任务、示教和分支对应的空间特征缓存。
- `trajectories`：每条轨迹一行：示教重放（replay）、BC 前缀（bc_prefix）、分支（branch，只存分支点之后的 49 帧，前缀指向 replay 或 bc_prefix）。
- `stage_pca`：只从训练分区拟合逐格子 PCA，再转换各分区并保存特征与投影参数。
- `main`：组织本文件执行流程：编码 D4 回放的空间视觉网格并拟合训练集 PCA，缓存当前模型复用的空间特征。

## eval_fresh_stage_one.py

位置：`learning/scripts/eval_fresh_stage_one.py`。

等待已批准的从零训练正常完成，再对best/latest执行同十个普通开发起点；不训练、不打开最终测试。

[查看代码原文](../../scripts/eval_fresh_stage_one.py)

直接依赖：`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/src/instruction.py`、`learning/scripts/route_one_holding_runner.py`、`learning/src/route_one_subgoals.py`、`learning/src/run_monitor.py`。

函数入口：

- `write_json`：原子写入运行证据，避免网页或其他进程读到半份JSON。
- `approved_plan`：只读取已确认正常监督配方，返回固定十起点及运行路径；不接触模型或仿真。
- `wait_for_training`：仅在训练正常达到预算后继续；暂停、失败、进程消失均停止，不自动续训或扩大实验。
- `checkpoint_candidates`：核对新架构来源并按完整主模型张量摘要去重；不按任务结果选择候选。
- `write_review`：提供完整成功和失败录像入口；所有更新次数从本次随机初始化起算，不涉及旧9000微调。
- `evaluate_normal`：复用已核验的普通控制及松爪撤离验收，每起点恢复同一初始物理状态，完整保存Windows证据。
- `main`：可先只核对计划；正式模式可等待训练，不重启训练，不改权重，不运行恢复实验。

## eval_holding_judge.py

位置：`learning/scripts/eval_holding_judge.py`。

在模型选择完成后检查既有9000次10回合，冻结相机编码并保存逐帧判断，不重训、不调门槛或接管控制。

[查看代码原文](../../scripts/eval_holding_judge.py)

直接依赖：`learning/src/holding_data.py`、`learning/src/holding_judge.py`、`learning/src/holding_labels.py`、`learning/src/holding_metrics.py`、`learning/src/holding_observation.py`、`learning/scripts/run_grasp_policy_pilot.py`、`learning/src/run_monitor.py`。

函数入口：

- `load_finished_judge`：严格加载开发示教BCE选出的best，小判断器选择阶段必须已经结束。
- `prepare_challenge`：从保存的原图像制作冻结特征，物体状态和接触只用于离线标签，绝不拼入输入。
- `save_predictions`：写逐帧分数及审计接触；CSV真值仅供人核验，不返回给生成或控制网络。
- `main`：对固定10回合逐帧检查，原始分数与示例0.1／0.9门槛均公开，最终部署门槛仍未选择。

## eval_recovery_finetune.py

位置：`learning/scripts/eval_recovery_finetune.py`。

执行已批准补抓微调的开发选权重与一次最终测试，保存完整轨迹及Windows视频；不更新任何模型权重。

[查看代码原文](../../scripts/eval_recovery_finetune.py)

直接依赖：`learning/scripts/audit_recovery_expansion.py`、`learning/src/closed_loop.py`、`learning/scripts/collect_branches.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/scripts/eval_route_one_placement_duration.py`、`learning/src/holding_data.py`、`learning/src/holding_labels.py`、`learning/src/instruction.py`、`learning/scripts/route_one_holding_runner.py`、`learning/src/route_one_subgoals.py`、`learning/src/run_monitor.py`。

被这些项目模块导入：`learning/scripts/eval_fresh_stage_one.py`。

函数入口：

- `select_candidate`：只读取开发结果：正常任务不低于基线，再按恢复类型宏平均、正常成功、低损失、早节点排序。
- `selection_check`：用正常任务退步的反例核对约束，并确认最终测试行会被拒绝。
- `candidate_files`：读取0次、普通开发best、5000次，按实际更新节点去重，不重复测相同权重。
- `PhysicalAudit.__init__`：建立空审计缓冲；第0次回调才取得当前现场。
- `PhysicalAudit.observe`：核对连续局部步号，记录当前观测；不在此处调用仿真step或选择动作。
- `PhysicalAudit.save`：保存接触原证据与因果持物标签，返回新执行过程是否曾真正拿稳。
- `render_video`：按每个真实控制帧导出固定／腕部双视角视频，不补造动作或成功画面。
- `write_video_index`：生成Windows直接可打开的逐回合审阅页，保留全部成功和未成功录像。
- `execute_case`：用既定现场和相同初始随机种子执行一个真实回合，完整保存计划、物理验收与录像。
- `run`：先完成开发选择并落盘，再只对基线和选中权重打开一次最终测试。
- `main`：按已批准的固定阶段执行评估，或仅检查不依赖模型的选权重约束。

## eval_route_one_closed_loop.py

位置：`learning/scripts/eval_route_one_closed_loop.py`。

运行路线一闭环并保存完整计划与实际轨迹；可显式选择原放盘验收或用户确认的松爪撤离验收。

[查看代码原文](../../scripts/eval_route_one_closed_loop.py)

直接依赖：`learning/src/artifact_paths.py`、`learning/src/closed_loop.py`、`learning/scripts/collect_branches.py`、`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/eval_wm.py`、`learning/src/instruction.py`、`learning/src/joint_data.py`、`learning/src/joint_transformer.py`、`learning/src/route_one_flow.py`、`learning/src/route_one_subgoals.py`、`learning/scripts/run_grasp_policy_pilot.py`、`learning/src/run_monitor.py`、`learning/scripts/train_route_one.py`、`learning/src/wm_data.py`、`learning/src/world_model.py`。

被这些项目模块导入：`learning/scripts/audit_recovery_expansion.py`、`learning/scripts/check_recovery_execution.py`、`learning/scripts/check_route_one_complete_execution.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/eval_fresh_stage_one.py`、`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/scripts/eval_route_one_placement_loop.py`、`learning/scripts/prepare_route_one_recovery_review.py`、`learning/scripts/qualify_recovery_evaluation.py`、`learning/scripts/route_one_holding_runner.py`。

函数入口：

- `read_rows`：以字典列表读取评估清单，保留 CSV 字段名。
- `training_start_ids`：收集训练示教已出现的任务与初始状态，用于标明布局覆盖情况。
- `padded_history`：取最近的历史记录并在不足时补齐，同时生成实际有效帧掩码。
- `RouteOneRunner.__init__`：加载冻结模型、标准化器、空间编码器及相机位置读出，初始化评估随机流。
- `RouteOneRunner.observe`：把当前相机和机械臂状态转换成模型所需的规范化观测。
- `RouteOneRunner.plan`：由真实历史预测目标、步数和联合动作块，按当前超过上限规则截取并还原动作。
- `check_bowl_following`：先检查合爪后手是否上抬，再用相机读出判断碗是否跟随；物体真值不参与此控制判断。
- `check_continuous_bowl_following`：跨动作块取最近的真实控制步，沿用原抬手与碗落后判据。
- `release_evidence`：按已经观测到的真实轨迹核对松爪和撤离；物体真值只供验收，不传给规划器。
- `episode_completed`：旧调用沿用首次环境成功；显式新验收要求实际松爪与稳定撤离均有证据。
- `run_episode`：执行原反馈控制并记录每步轨迹；可显式使用完整松爪撤离作为整回合终点。
- `save_episode`：把实际状态、动作、相机帧和每次计划写入可复查产物，支持从示教恢复的起点信息。
- `main`：加载任务起点和权重，逐回合执行现有控制协议并保存汇总。

## finetune_route_one_holding.py

位置：`learning/scripts/finetune_route_one_holding.py`。

按已确认配置微调读取持物判断的联合主模型；冻结判断器与视觉缓存，保存完整状态，准备阶段绝不触发关机。

[查看代码原文](../../scripts/finetune_route_one_holding.py)

直接依赖：`learning/src/holding_conditioned_transformer.py`、`learning/src/holding_data.py`、`learning/src/holding_joint_data.py`、`learning/src/recovery_joint_data.py`、`learning/src/run_monitor.py`、`learning/scripts/train_route_one.py`。

被这些项目模块导入：`learning/scripts/check_holding_joint_data.py`、`learning/scripts/check_recovery_training.py`、`learning/scripts/preflight_route_one_holding.py`。

函数入口：

- `require_approval`：要求数据、输入及配方三项已确认，防止候选配置或准备任务误启动正式训练。
- `load_connected_data`：核对原完整示教、标准化和持物分数；仅按显式配置附加独立补抓窗口。
- `train`：先验第0次接入基线，按固定配方更新与验证；无改善或到上限结束，暂停／失败单独记录。
- `main`：仅在明确确认的配置下执行一次新目录训练；准备与本入口本身均不直接关机。

## prepare_holding_labels.py

位置：`learning/scripts/prepare_holding_labels.py`。

按已批准因果规则为53条原示教制作独立判断器标签，核对摘要并保存覆盖统计，不删任何原动作。

[查看代码原文](../../scripts/prepare_holding_labels.py)

直接依赖：`learning/scripts/collect_holding_contacts.py`、`learning/src/holding_labels.py`。

函数入口：

- `prepare_labels`：校验53条证据与源文件摘要，分别保存训练／开发标签，不允许自动改变样本和阈值。
- `main`：读取固定正式配置，执行一次有版本目录的标签制作。

## prepare_holding_wrist_features.py

位置：`learning/scripts/prepare_holding_wrist_features.py`。

用冻结ResNet18与原PCA编码已对齐腕部画面，构建同53条示教的紧凑缓存，保持标签、动作和标准化不变。

[查看代码原文](../../scripts/prepare_holding_wrist_features.py)

直接依赖：`learning/src/encode_features.py`、`learning/src/holding_data.py`、`learning/src/holding_observation.py`、`learning/scripts/run_grasp_policy_pilot.py`、`learning/src/run_monitor.py`。

被这些项目模块导入：`learning/scripts/check_recovery_execution.py`、`learning/scripts/prepare_recovery_training.py`。

函数入口：

- `raw_spatial_features`：完全沿用现有编码顺序与两次float16舍入，返回标准化前16×128特征，不重新拟合PCA。
- `prepare`：原轨迹键逐项相同，仅重新排列紧凑缓存行号；行号变化不代表数据划分或动作变化。
- `main`：读取腕部对照配置，缓存原53示教新视角，不提前编码挑战来选择权重。

## prepare_recovery_training.py

位置：`learning/scripts/prepare_recovery_training.py`。

汇合22条已通过补抓示教，冻结编码相机与持物分数并制作完整老师动作标签；不创建优化器或启动训练。

[查看代码原文](../../scripts/prepare_recovery_training.py)

直接依赖：`learning/src/holding_data.py`、`learning/src/holding_observation.py`、`learning/src/holding_runtime.py`、`learning/scripts/prepare_holding_wrist_features.py`、`learning/src/route_one_subgoals.py`、`learning/scripts/run_grasp_policy_pilot.py`。

被这些项目模块导入：`learning/scripts/check_recovery_execution.py`、`learning/scripts/prepare_recovery_evaluation.py`。

函数入口：

- `write_csv`：按明确列名写UTF-8清单；用于独立准备目录，不覆盖原43／10与19条清单。
- `accepted_records`：合并原19条和修复后三条，核对唯一失败现场，拒绝把原三条失败版本再次列入。
- `validate_observations`：验证动作与后观测、历史／老师掩码和摘要，旧错误动作必须全部不监督。
- `recovery_subgoal_rows`：沿用既定选帧／松爪／撤离规则，只为老师动作制作目标和步数标签，末段全保留。
- `causal_probabilities`：批量重现腕部判断器的连续八帧因果窗口；当前帧动作和未来帧均不能进入输入。
- `prepare`：只写新准备目录，核对冻结源文件，产生可供训练入口加载的独立缓存和证据。
- `main`：只执行离线编码和标签准备；无训练、仿真接管、扩量或关机入口。

## prepare_route_one_recovery_review.py

位置：`learning/scripts/prepare_route_one_recovery_review.py`。

只读整理既有示教的重抓线索与模型输入证据，核对连续检测；不生成正式训练配方、不启动训练或仿真。

[查看代码原文](../../scripts/prepare_route_one_recovery_review.py)

直接依赖：`learning/scripts/eval_route_one_closed_loop.py`、`learning/src/holding_observation.py`、`learning/src/joint_data.py`、`learning/src/route_one_subgoals.py`、`learning/scripts/train_route_one.py`。

被这些项目模块导入：`learning/scripts/audit_recovery_sources.py`。

函数入口：

- `read_rows`：读取既有CSV，不修改源标签或示教白名单。
- `write_json`：将离线审阅结果写入指定目录，使用真实换行而不是转义字符串尾巴。
- `command_retry_candidates`：找首次放盘前的合爪、张开、再合爪序列；只作为复查线索，不直接认定滑落。
- `collect_existing_candidates`：扫描全部既有训练／验证示教，分开记录命令重试线索，不把验证动作混入训练。
- `inspect_saved_detection`：将既有9000次轨迹交给新检测核对提示及真值；不重新执行，不推断重算后的成功率。
- `inspect_sample_flow`：用9000次原标准化与原标签核对恢复片段，展示历史、目标、长度、未来动作的实际张量。
- `main`：生成待审阅恢复资料及既有轨迹检测核对；整个入口不创建模型优化器或执行仿真。

## prepare_route_one_subgoals.py

位置：`learning/scripts/prepare_route_one_subgoals.py`。

读取已批准的完整示教回放，生成覆盖全部有效动作的目标与步数标签，以及可选的选帧预览。

[查看代码原文](../../scripts/prepare_route_one_subgoals.py)

直接依赖：`learning/src/joint_data.py`、`learning/src/route_one_subgoals.py`。

被这些项目模块导入：`learning/scripts/check_route_one_release_subgoals.py`、`learning/scripts/check_route_one_subgoal_coverage.py`、`learning/scripts/eval_route_one_complete_tasks.py`。

函数入口：

- `replay_labels`：按中间目标、可选松爪撤离目标和末帧生成全部动作监督。
- `write_preview`：输出每个目标前、当前和后面的真实相机图，并用中文显示技能与帧号。
- `write_labels`：通过临时文件原子写入目标索引 CSV，避免留下半份标签。
- `load_release_criteria`：读取用户明确确认的独立配置，不提供未经确认的默认判据。
- `main`：读取已批准清单与选帧阈值，生成训练标签和选帧预览。

## prepare_route_three_data.py

位置：`learning/scripts/prepare_route_three_data.py`。

筛出末帧仍满足任务成功条件的原始完整示教，生成当前联合监督训练白名单；文件名沿用旧称路线三。

[查看代码原文](../../scripts/prepare_route_three_data.py)

直接依赖：`learning/src/wm_data.py`。

函数入口：

- `successful_replays`：保留动作与帧对齐、末帧任务成功的完整原始示教，排除有意扰动分支。
- `write_manifest`：原子写入筛选后的成功示教白名单及统计字段。
- `main`：检查原始回放缓存并生成当前联合监督训练使用的白名单。

## render_holding_contact_evidence.py

位置：`learning/scripts/render_holding_contact_evidence.py`。

把逐帧对齐的原示教与新接触证据绘成时间图和Windows录像；不执行仿真或训练。

[查看代码原文](../../scripts/render_holding_contact_evidence.py)

函数入口：

- `video_frame`：展示原观测和同帧左右接触，只写原始证据，不生成持物类别结论。
- `render_timeline`：绘制实际开度、碗高度和四类原始接触时间线，不选择标签阈值。
- `main`：读取一条已对齐的接触NPZ和原图像，保存可复查时间图、全部原帧录像与代表性预览。

## render_holding_judge_report.py

位置：`learning/scripts/render_holding_judge_report.py`。

把已完成的小判断器首训与挑战结果绘成曲线和Windows核验录像，不运行仿真、优化或更改分类门槛。

[查看代码原文](../../scripts/render_holding_judge_report.py)

函数入口：

- `read_scores`：读取离线逐帧分数与接触审计CSV，维持原始观测顺序。
- `plot_training`：画实际训练与逐示教开发BCE，标出选中轮次和早停点，不把开发集称为独立测试。
- `plot_challenge`：画全部十回合分数，红色仅表示明确空手却高分报拿着，灰色表示物理标签不明确。
- `annotated_frame`：把原相机画面、过去动作、物理证据及同帧分数放在一起，避免把命令当成抓住事实。
- `render_failure`：为已存在的失败回合保存全部原帧录像与一张明确误判预览，不追加任何仿真动作。
- `main`：只处理已完成结果，将录像写到Windows指定目录，完整解码验证导出。

## render_recovery_expansion.py

位置：`learning/scripts/render_recovery_expansion.py`。

把补抓扩充数据逐条导出Windows双视角录像和可筛选审阅页；可随采集增量导出，不运行仿真或训练。

[查看代码原文](../../scripts/render_recovery_expansion.py)

直接依赖：`learning/scripts/collect_holding_contacts.py`、`learning/scripts/collect_recovery_expansion.py`、`learning/scripts/render_recovery_teacher_pilot.py`。

被这些项目模块导入：`learning/scripts/retest_recovery_teacher.py`。

函数入口：

- `available_records`：合并已原子写完的录制；任务尚未结束时也能导出，最终以各任务汇总为准。
- `copy_atomic`：复制完再替换目标，网页或用户不会读到半段视频。
- `render_record`：导出一条全程双视角录像，拒绝样片仍显示未通过，保持错误动作标签为0。
- `escape`：把来源与错误文字安全写入本地HTML，避免JSON中的符号破坏页面。
- `review_picks`：优先给出新恢复、持物后失去接触及未通过各一例，完整列表仍全部保留。
- `make_review_reel`：无重编码拼接三条代表录像供用户优先审阅，不新增或替换任何示教数据。
- `write_index`：生成按任务、失败类型和验收状态筛选的审阅页；明确这是老师数据而不是模型评估。
- `main`：随数据完成逐条导出，两个采集任务全部结束且录像齐全后结束；不创建自动化任务。

## render_recovery_teacher_pilot.py

位置：`learning/scripts/render_recovery_teacher_pilot.py`。

把两条自动补抓老师样片导出为Windows双视角录像和中文审阅页；只读已采集结果，不运行仿真或训练。

[查看代码原文](../../scripts/render_recovery_teacher_pilot.py)

被这些项目模块导入：`learning/scripts/render_recovery_expansion.py`。

函数入口：

- `fonts`：读取Windows现有中文字体，不安装依赖或从网络下载资源。
- `frame_panel`：把同帧双视角、已执行命令和物理证据放在一起，明确旧历史不作监督。
- `actual_release_frame`：独立读实际开爪事件，不因撤离未达标就错误地写成尚未松爪。
- `key_frames`：选接管、重新拿起、放盘、实际开爪、撤离和末帧，缺失事件明确标出。
- `contact_sheet`：生成六个关键时刻的并排画面，未达到的时刻留白而不是拿别帧冒充。
- `write_html`：生成仅查看录像和数字的本地中文页面，不提供训练或批量采集按钮。
- `main`：只读两个已完成样片，导出Windows和学习网站媒体副本，并核对复制摘要。

## retest_recovery_teacher.py

位置：`learning/scripts/retest_recovery_teacher.py`。

只在原三条失物现场复验修复后的离线老师，保留旧版对照并导出Windows审阅；不训练或扩量。

[查看代码原文](../../scripts/retest_recovery_teacher.py)

直接依赖：`learning/scripts/collect_holding_contacts.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/src/reactive_recovery_teacher.py`、`learning/src/recovery_teacher.py`、`learning/scripts/render_recovery_expansion.py`、`learning/scripts/route_one_holding_runner.py`、`learning/src/run_monitor.py`、`learning/scripts/verify_recovery_expansion.py`。

函数入口：

- `PoseEvidenceRecorder.__init__`：先建额外审计列表，再由原录制器追加第0帧。
- `PoseEvidenceRecorder.append_observation`：保留原双相机／物理证据，并附加同一实际观测的物体朝向。
- `PoseEvidenceRecorder.set_next_goal`：标记下一条老师动作所追的绝对目标，不执行控制。
- `PoseEvidenceRecorder.act`：沿用原实际执行并记录目标是否已知；原历史不虚构目标。
- `PoseEvidenceRecorder.bowl_pose`：取得最新实际碗位置／朝向，不能复用接管时位置作为后续当前值。
- `PoseEvidenceRecorder.audit_arrays`：在原审计中加物体朝向与老师目标，模型候选数据仍由原白名单另存。
- `load_cases`：固定原三个先持物后失去接触现场，不搜索新案例或改变旧接管帧。
- `load_pose_cache`：核对成功示教逐帧物体位置与已精确重放补采的朝向缓存。
- `verify_repair`：重算原数据边界，并验证旧前缀不变、任何搬运都先有真实持物许可。
- `write_review`：生成原三例旧版／修复后成对审阅页，不把老师效果称为主模型成功率。
- `main`：固定三例各一次新老师复验，旧数据与教材清单不覆盖，完整交用户审阅。

## route_one_holding_runner.py

位置：`learning/scripts/route_one_holding_runner.py`。

把冻结腕部持物判断与新增持物输入的联合主模型接进现有闭环，保留原控制与完整松爪撤离规则。

[查看代码原文](../../scripts/route_one_holding_runner.py)

直接依赖：`learning/src/closed_loop.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/src/holding_conditioned_transformer.py`、`learning/src/holding_runtime.py`、`learning/src/route_one_flow.py`、`learning/src/route_one_subgoals.py`。

被这些项目模块导入：`learning/scripts/check_dual_view.py`、`learning/scripts/check_recovery_execution.py`、`learning/scripts/collect_recovery_expansion.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/diagnose_fresh_stage_one.py`、`learning/scripts/eval_fresh_stage_one.py`、`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/prepare_fresh_stage_one.py`、`learning/scripts/qualify_recovery_evaluation.py`、`learning/scripts/retest_recovery_teacher.py`。

函数入口：

- `make_holding_env`：创建同时提供固定与腕部RGB的原LIBERO任务；控制器、初始状态与步频保持原配置。
- `RouteOneHoldingRunner.__init__`：加载接入版主权重及冻结腕部best，沿用原标准化、采样和控制设置。
- `RouteOneHoldingRunner.reset_holding`：新回合清空真实持物历史与审计日志，保留共享编码器和所有权重。
- `RouteOneHoldingRunner.accept_actual_observation`：每个真实控制步追加腕部画面与机械臂，生成同一帧持物分数供下一次主模型重算。
- `RouteOneHoldingRunner.record_holding_estimate`：从已追加的因果腕部历史计算当前分数；只向主模型提供概率与是否确定。
- `RouteOneHoldingRunner.prime_holding_history`：用接管前完整真实历史初始化最近八个持物分数；每个分数仍只看其当时及之前七帧。
- `RouteOneHoldingRunner.plan`：把真实八帧持物分数与原历史一起送入主模型，目标／步数／联合流的生成流程保持原样。
- `run_holding_episode`：通过原闭环的真实观测回调接入小判断器，不新增空手即终止或手工重抓规则。
- `validate_recovery_history`：恢复接口只接受真实双相机、八维状态和已执行七维动作；拒绝真值或监督字段混入。
- `prepare_holding_recovery_start`：核对现场末帧、初始化真实持物历史，再从相同失败现场计算首个计划，不执行动作。
- `run_holding_recovery_episode`：保留接管前历史并执行最多300个新动作；腕部步号连续，物理审计回调不进入主模型。

## summarize_holding_finetune.py

位置：`learning/scripts/summarize_holding_finetune.py`。

核对已结束的持物接入微调，导出真实损失曲线与Windows报告，更新学习记录；不追加训练或仿真。

[查看代码原文](../../scripts/summarize_holding_finetune.py)

函数入口：

- `digest`：流式计算报告所引用的权重或配置摘要。
- `read_json`：读取已经原子写入的训练记录，不接触运行中的模型对象。
- `verify_result`：核对正常结束状态、最优／最后权重、源文件快照和冻结文件，防止把准备任务当正式结果。
- `inspect_projection`：只读检查持物投影是否被更新及所选权重是否仍等于原9000模型，不把非零权重当作任务成功。
- `render_curves`：展示固定验证随机流的四项损失及选权重评分，训练曲线是每500更新区间平均。
- `publish`：保存完成报告、逐次指标和图像，记录局限，保持原基线和所有训练权重不变。
- `main`：仅汇总已完成结果，结果缺失或校验失败时停止，不自行训练、测试或关机。

## train_holding_judge.py

位置：`learning/scripts/train_holding_judge.py`。

执行用户批准的独立持物小判断器首训，冻结主系统，以逐示教开发BCE选权重并记录明确早停原因。

[查看代码原文](../../scripts/train_holding_judge.py)

直接依赖：`learning/src/holding_data.py`、`learning/src/holding_judge.py`、`learning/src/holding_metrics.py`、`learning/src/run_monitor.py`。

函数入口：

- `assert_approved`：拒绝误改训练数值或启用控制，确保入口只运行用户已经确认的首训。
- `save_checkpoint`：原子保存独立网络、优化器、停止计数和随机状态；不保存或改写主模型。
- `train`：最多50轮；每轮抽N个明确窗口并验证，8轮严格未改善则停止，不自动续训。
- `main`：仅接受正式配置、独立输出目录与设备，禁止暗中覆盖权重或接管控制器。

## train_route_one.py

位置：`learning/scripts/train_route_one.py`。

训练当前路线一的目标头、步数头及视觉动作联合流匹配，并保存验证指标与续训状态。

[查看代码原文](../../scripts/train_route_one.py)

直接依赖：`learning/src/holding_conditioned_transformer.py`、`learning/src/holding_joint_data.py`、`learning/src/joint_data.py`、`learning/src/joint_optimizer.py`、`learning/src/joint_transformer.py`、`learning/src/route_one_flow.py`、`learning/src/route_one_subgoals.py`、`learning/src/run_monitor.py`、`learning/src/wm_data.py`。

被这些项目模块导入：`learning/scripts/check_dual_view.py`、`learning/scripts/check_holding_joint_data.py`、`learning/scripts/check_rope2d_muon.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/finetune_route_one_holding.py`、`learning/scripts/prepare_fresh_stage_one.py`、`learning/scripts/prepare_route_one_recovery_review.py`。

函数入口：

- `load_samplers`：仅加载白名单内训练与验证示教到设备，使用训练统计量构建目标条件采样器。
- `validate_dual_recipe`：核实双相机顺序、预算与两种优化器的可比条件，不授予训练许可。
- `training_budget`：将实际更新上限与学习率曲线分开，原长训与检查点暂停规则保持兼容。
- `validate_fresh_run`：校验第一阶段只从随机主模型开始、只用正常示教；不检查用户确认，以便先准备输入。
- `require_training_confirmation`：在任何数据加载或显存试更新之前校验本轮完整配方确认，历史配置维持原入口约定。
- `load_configured_samplers`：仅按正常白名单加载43／10示教，可附加冻结判断器预测；不读取任何旧主模型权重。
- `build_model`：随机建立主干与输出头；可选零初始化持物输入，不加载旧模型或旧优化器状态。
- `optimizer_for`：按配置建立 Muon＋辅助 AdamW 或历史 AdamW，并创建统一半精度梯度缩放器。
- `learning_rate_schedule`：创建预热与余弦衰减的学习率调度器，不改变配置中的训练总步数。
- `sample_scales`：分别计算样本数权重与有效未来步数权重，保证微批累积的损失口径一致。
- `train_update`：对一次已抽取的训练批次进行微批累积、梯度裁剪和优化更新，返回更新是否实际生效及分项指标。
- `evaluate`：用固定验证随机流遍历验证窗口，按样本或有效步加权汇总损失与步数命中率。
- `probe_memory`：用临时模型执行一次更新以检查显存占用，包括优化器缓冲；不会修改正式训练权重。
- `check_microbatch`：按现有允许列表尝试微批大小，返回通过显存检查的设置。
- `save_atomic`：先保存临时权重文件再替换目标，失败时清理临时文件。
- `file_digest`：计算文件的 SHA-256 摘要，跟踪标签和白名单版本。
- `run_training`：执行目标／步数预热及联合训练，记录验证、早停和续训状态。
- `main`：解析训练或续训参数，检查数据与显存，取得运行锁后进入正式训练。

## artifact_paths.py

位置：`learning/src/artifact_paths.py`。

在用户清理旧权重后，只为历史复现显式解析归档位置；新模型训练初始化不得使用本模块。

[查看代码原文](../../src/artifact_paths.py)

被这些项目模块导入：`learning/scripts/check_holding_conditioned_transformer.py`、`learning/scripts/check_rope2d_muon.py`、`learning/scripts/eval_route_one_closed_loop.py`。

函数入口：

- `historical_weight`：返回原文件或校验通过的归档文件；只读解析，不复制回工作区，也不初始化模型。

## closed_loop.py

位置：`learning/src/closed_loop.py`。

封装 LIBERO 环境创建、初始状态恢复、相机与机械臂观测转换和公共闭环执行。

[查看代码原文](../../src/closed_loop.py)

被这些项目模块导入：`learning/scripts/analyze_branches.py`、`learning/scripts/audit_recovery_expansion.py`、`learning/scripts/collect_branches.py`、`learning/scripts/collect_holding_challenge.py`、`learning/scripts/collect_holding_contacts.py`、`learning/scripts/collect_holding_wrist_views.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/diagnose_closed_loop_failures.py`、`learning/scripts/diagnose_fresh_stage_one.py`、`learning/scripts/eval_bc_closed_loop.py`、`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/qualify_recovery_evaluation.py`、`learning/scripts/route_one_holding_runner.py`、`learning/scripts/run_grasp_policy_pilot.py`。

函数入口：

- `make_env`：按任务创建离屏 LIBERO 环境和官方初始状态；使用末端位姿增量控制。
- `layout_seed`：固定物体（柜子、炉子）摆放用的随机种子，只由 (任务, 初始状态) 决定。
- `reset_to`：先 reset 再设初始状态，并清零回合计数。返回观测。
- `success`：读取环境自身的任务成功判定，返回布尔值。
- `obs_image`：取出固定相机图像并翻转为与示教一致的方向，返回连续内存的像素数组。
- `state_from_obs`：拼接末端位置三维、轴角姿态三维和两指位置，返回八维机械臂状态。
- `run_episode`：跑一个回合。settle：开始前先执行几步“不动”让物体落稳（初始状态里物体可能略微悬空）。

## encode_features.py

位置：`learning/src/encode_features.py`。

用冻结的 ResNet18 编码示教视频并缓存视觉特征，同时缓存任务文本特征。

[查看代码原文](../../src/encode_features.py)

直接依赖：`learning/src/instruction.py`。

被这些项目模块导入：`learning/scripts/audit_replay_alignment.py`、`learning/scripts/check_features.py`、`learning/scripts/encode_wm_features.py`、`learning/scripts/eval_bc_closed_loop.py`、`learning/scripts/prepare_holding_wrist_features.py`、`learning/scripts/probe_object_position.py`、`learning/scripts/run_finetune_layer4.py`、`learning/scripts/run_grasp_policy_pilot.py`、`learning/scripts/run_spatial_bc.py`。

函数入口：

- `build_visual_encoder`：加载 ImageNet 预训练 ResNet18，移除分类层并冻结参数；输出每帧 512 维特征。
- `preprocess`：将批量图像从 uint8 转为零到一浮点数，缩放尺寸并按 ImageNet 通道统计量标准化。
- `encode_frames`：在评估模式且不记录梯度的条件下分批编码图像；按原帧顺序返回 CPU 上的特征。
- `decode_episode`：从 mp4 里取出一个 episode 的全部帧：(L,3,256,256) uint8；帧数必须等于元数据里的 length。
- `cache_episode`：提取并保存一个 episode 一路相机的特征；只追加，已存在的文件不覆盖（返回 None）。
- `initial_subset`：首次验证用的小子集：每个任务各 1 个训练 episode + 任务 34 的 1 个验证 episode（路线图：2 条 train + 1 条 val）。
- `encode_texts`：调用共享文本编码器，保留历史接口所需的逐指令汇总特征。
- `cache_texts`：语言来自原始指令（configs/tasks.yaml 里的 language_dataset），不是任务编号；按唯一指令缓存。
- `main`：解析编码范围、图像尺寸和批量参数，缓存指定示教的视觉特征及任务文本。

## holding_conditioned_transformer.py

位置：`learning/src/holding_conditioned_transformer.py`。

让联合生成主模型读取冻结判断器的持物分数和确定标记；新增投影零初始化以兼容9000次基线。

[查看代码原文](../../src/holding_conditioned_transformer.py)

直接依赖：`learning/src/instruction.py`、`learning/src/joint_transformer.py`、`learning/src/route_one_subgoals.py`。

被这些项目模块导入：`learning/scripts/check_holding_conditioned_transformer.py`、`learning/scripts/check_recovery_training.py`、`learning/scripts/check_rope2d_muon.py`、`learning/scripts/finetune_route_one_holding.py`、`learning/scripts/preflight_route_one_holding.py`、`learning/scripts/route_one_holding_runner.py`、`learning/scripts/train_route_one.py`。

函数入口：

- `HoldingConditionedJointTransformer.__init__`：建立两维到原主干宽度的投影，其余结构与原路线一一致，新增768参数初始贡献为零。
- `HoldingConditionedJointTransformer.load_baseline_state`：装入原9000次参数，仅允许新增持物投影缺失，不容许其他层漏装或误装。
- `HoldingConditionedJointTransformer.encode_history`：把每个真实历史帧的[p,确定标记]加入对应状态令牌，不读取未来持物标签或传播梯度到判断器。
- `HoldingConditionedJointTransformer.encode_observation_batch`：将训练批次中的因果持物历史接入同一入口；原目标、长度和联合流损失保持不变。

## holding_contact.py

位置：`learning/src/holding_contact.py`。

从仿真几何接触对提取左右手指原始证据；不定义持物标签，不供部署模型读取真值。

[查看代码原文](../../src/holding_contact.py)

被这些项目模块导入：`learning/scripts/audit_holding_contacts.py`、`learning/scripts/check_holding_contact.py`、`learning/scripts/collect_holding_contacts.py`。

函数入口：

- `finger_contact_flags`：按无方向接触对分别标记指垫与全手指接触；双侧接触仅是几何事实。

## holding_data.py

位置：`learning/src/holding_data.py`。

为持物判断器读取已隔离的缓存与标签，按八帧真实历史组装输入，标准化直接复用9000次权重。

[查看代码原文](../../src/holding_data.py)

直接依赖：`learning/src/holding_observation.py`、`learning/src/wm_data.py`。

被这些项目模块导入：`learning/scripts/audit_holding_wrist_data.py`、`learning/scripts/audit_recovery_sources.py`、`learning/scripts/check_holding_judge.py`、`learning/scripts/check_holding_runtime.py`、`learning/scripts/check_recovery_execution.py`、`learning/scripts/check_recovery_training.py`、`learning/scripts/collect_holding_challenge.py`、`learning/scripts/collect_holding_wrist_views.py`、`learning/scripts/eval_holding_judge.py`、`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/finetune_route_one_holding.py`、`learning/scripts/preflight_route_one_holding.py`、`learning/scripts/prepare_holding_wrist_features.py`、`learning/scripts/prepare_recovery_evaluation.py`、`learning/scripts/prepare_recovery_training.py`、`learning/scripts/qualify_recovery_evaluation.py`、`learning/scripts/train_holding_judge.py`、`learning/src/holding_joint_data.py`、`learning/src/holding_runtime.py`、`learning/src/recovery_joint_data.py`。

函数入口：

- `file_digest`：流式计算输入文件摘要，避免把大特征缓存一次读入第二份内存。
- `write_json`：原子写入有限数值JSON，避免网站读到未完成文件。
- `load_baseline`：只恢复9000次标准化并核对固定摘要，不实例化或更新主网络。
- `load_demo_episodes`：只读取53条原示教对应缓存，验证证据与标签版本，保持整条示教的训练／开发隔离。
- `HoldingDataset.__init__`：标准化每条原观测，并建立逐帧索引与逐示教合格窗口列表。
- `HoldingDataset.observation`：对每个当前帧只取过去七帧及当前帧，左侧补零，a[t]永远不进入观测t。
- `HoldingDataset.draw_epoch`：按批准的等示教方式有放回抽N次；N为全部明确标签数，不强行平衡类别。

## holding_joint_data.py

位置：`learning/src/holding_joint_data.py`。

将冻结腕部判断器在原53条示教上的因果分数接入联合训练窗口，不新增动作标签或拟合标准化。

[查看代码原文](../../src/holding_joint_data.py)

直接依赖：`learning/src/holding_data.py`。

被这些项目模块导入：`learning/scripts/check_holding_joint_data.py`、`learning/scripts/finetune_route_one_holding.py`、`learning/scripts/train_route_one.py`、`learning/src/recovery_joint_data.py`。

函数入口：

- `HoldingJointSampler.__init__`：保存与原全局缓存行号一致的两维持物观测，不重新抽样或改变窗口。
- `HoldingJointSampler.batch`：按原历史行号提取同帧[p,c]，左侧缺失历史补零，绝不读取未来行号。
- `connect_holding_predictions`：按示教身份和帧号对齐既有best判断器分数，未使用物体真值或未来分类标签。

## holding_judge.py

位置：`learning/src/holding_judge.py`。

独立持物判断网络：只读冻结的真实观测历史，预测持物分数，不接触仿真真值或控制动作。

[查看代码原文](../../src/holding_judge.py)

直接依赖：`learning/src/holding_observation.py`。

被这些项目模块导入：`learning/scripts/check_holding_judge.py`、`learning/scripts/eval_holding_judge.py`、`learning/scripts/train_holding_judge.py`、`learning/src/holding_runtime.py`。

函数入口：

- `HoldingJudge.__init__`：建立已批准的120289参数小网络；视觉编码器和主生成模型不属于本网络。
- `HoldingJudge.aligned_inputs`：将转移a[t−1]对齐到观测t；窗口最早帧无上一动作，补齐帧也无上一动作。
- `HoldingJudge.forward`：返回当前帧logit；无效帧即使带非零填充值也不更新循环状态。
- `classify_scores`：按显式提供的双门槛产生三种外部结果；不内置或默认选择尚未批准的部署门槛。

## holding_labels.py

位置：`learning/src/holding_labels.py`。

用已批准的过去三帧接触与局部相对运动制作离线标签，物体真值绝不作为判断器输入。

[查看代码原文](../../src/holding_labels.py)

被这些项目模块导入：`learning/scripts/audit_recovery_expansion.py`、`learning/scripts/audit_right_finger.py`、`learning/scripts/check_holding_judge.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/eval_holding_judge.py`、`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/prepare_holding_labels.py`、`learning/scripts/qualify_recovery_evaluation.py`、`learning/scripts/verify_recovery_expansion.py`。

函数入口：

- `contact_facts`：从每帧原始接触对恢复全夹爪接触和夹爪外接触，掌部也属于夹爪。
- `causal_holding_labels`：只看当前及过去三帧生成1／0／-1标签；-1表示不计分类损失，返回逐帧原因与审计证据。

## holding_metrics.py

位置：`learning/src/holding_metrics.py`。

离线统计持物判断误差、拒判覆盖和分数校准；示例门槛不写入运行控制器。

[查看代码原文](../../src/holding_metrics.py)

被这些项目模块导入：`learning/scripts/eval_holding_judge.py`、`learning/scripts/train_holding_judge.py`。

函数入口：

- `predict_logits`：按时间顺序评估全部观测；只返回当前持物logit，不生成或执行动作。
- `equal_episode_bce`：先在各示教明确标签上平均BCE，再等权平均示教，灰区不参与损失。
- `score_metrics`：报告两类误判、所有观测上的拒判比例及每条轨迹明细；不以拒判隐藏分母。

## holding_observation.py

位置：`learning/src/holding_observation.py`。

定义独立持物判断器的观测接口和冻结保护，不构建判断网络或选择尚未确认的标签与置信门槛。

[查看代码原文](../../src/holding_observation.py)

直接依赖：`learning/src/route_one_subgoals.py`、`learning/src/world_model.py`。

被这些项目模块导入：`learning/scripts/check_holding_judge.py`、`learning/scripts/check_holding_observation.py`、`learning/scripts/check_holding_runtime.py`、`learning/scripts/eval_holding_judge.py`、`learning/scripts/prepare_holding_wrist_features.py`、`learning/scripts/prepare_recovery_training.py`、`learning/scripts/prepare_route_one_recovery_review.py`、`learning/src/holding_data.py`、`learning/src/holding_judge.py`、`learning/src/holding_runtime.py`。

函数入口：

- `freeze_reused_models`：冻结复用模型的全部参数并置为评估模式；不会加载权重、建优化器或更新模型。
- `prepare_holding_observation`：按现有八帧接口检查输入并切断梯度，拒绝未来目标、动作或物体真值等额外参数。

## holding_runtime.py

位置：`learning/src/holding_runtime.py`。

将冻结腕部持物判断器接到真实观测流，显式对齐图像、机械臂和已执行动作；本模块不决定控制分支。

[查看代码原文](../../src/holding_runtime.py)

直接依赖：`learning/src/holding_data.py`、`learning/src/holding_judge.py`、`learning/src/holding_observation.py`。

被这些项目模块导入：`learning/scripts/check_holding_runtime.py`、`learning/scripts/check_recovery_training.py`、`learning/scripts/prepare_recovery_training.py`、`learning/scripts/route_one_holding_runner.py`。

函数入口：

- `wrist_image_from_observation`：只取腕部RGB并沿用项目180度方向约定，不读取物体位置或成功标记。
- `WristHoldingRuntime.__init__`：核对腕部最佳权重及标准化，冻结小判断器；门槛未给定时只提供分数并标为证据不足。
- `WristHoldingRuntime.reset`：开始新轨迹时清除八帧缓存，不改权重，也不把上一回合隐藏信息带进来。
- `WristHoldingRuntime.append`：追加同一真实控制步的画面和状态；前动作必须是到达这一帧已经实际执行的动作。
- `WristHoldingRuntime.observation`：只编码尚未缓存的腕部帧，构造与离线训练相同的左补齐历史和七条过去动作。
- `WristHoldingRuntime.estimate`：返回当前持物分数；门槛必须由外部配置明确给定，这里不会丢弃动作或结束回合。

## instruction.py

位置：`learning/src/instruction.py`。

用本地冻结文本编码器生成指令词向量、有效词掩码及策略所需的汇总向量。

[查看代码原文](../../src/instruction.py)

被这些项目模块导入：`learning/scripts/check_dual_view.py`、`learning/scripts/check_holding_conditioned_transformer.py`、`learning/scripts/check_recovery_execution.py`、`learning/scripts/check_rope2d_muon.py`、`learning/scripts/diagnose_fresh_stage_one.py`、`learning/scripts/eval_fresh_stage_one.py`、`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/scripts/eval_route_one_placement_loop.py`、`learning/src/encode_features.py`、`learning/src/holding_conditioned_transformer.py`、`learning/src/joint_data.py`、`learning/src/joint_transformer.py`。

函数入口：

- `InstructionFeatures.policy_vector`：对有效词向量取掩码均值，返回每条指令一个策略条件向量。
- `encode_instructions`：把任务文字编码为词向量和有效词掩码；只使用项目现有的本地模型权重。

## joint_data.py

位置：`learning/src/joint_data.py`。

从已批准的成功示教建立联合生成样本，对齐历史、未来动作、目标帧和剩余步数。

[查看代码原文](../../src/joint_data.py)

直接依赖：`learning/src/instruction.py`、`learning/src/route_one_subgoals.py`、`learning/src/wm_data.py`。

被这些项目模块导入：`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/scripts/prepare_route_one_recovery_review.py`、`learning/scripts/prepare_route_one_subgoals.py`、`learning/scripts/train_route_one.py`、`learning/src/recovery_joint_data.py`。

函数入口：

- `replay_sequences`：把成功示教白名单与缓存逐项核对，拒绝重复或不匹配记录并返回指定分区序列。
- `dual_view_store`：只为已批准的示教接上同帧腕部特征，校验两路来源、物理状态、动作和末帧。
- `JointWindowSampler.__init__`：初始化历史与未来窗口，并为任务文字加载冻结的词向量和掩码。
- `JointWindowSampler.batch`：返回对齐的历史观测、已执行动作和未来监督；动作 a[t] 对应执行后的视觉帧 t+1。
- `JointSubgoalSampler.__init__`：校验目标索引和已批准示教，建立起点、目标行号、真实剩余步数及截断长度。
- `JointSubgoalSampler.batch`：按索引组装目标和联合生成监督，生成有效步掩码及一到三十二步／超过上限的类别标签。

## joint_optimizer.py

位置：`learning/src/joint_optimizer.py`。

将原生 Muon 用于 Transformer 内部矩阵，其余参数用 AdamW，并协调 AMP、调度与续训状态。

[查看代码原文](../../src/joint_optimizer.py)

被这些项目模块导入：`learning/scripts/check_dual_view.py`、`learning/scripts/check_rope2d_muon.py`、`learning/scripts/prepare_fresh_stage_one.py`、`learning/scripts/train_route_one.py`。

函数入口：

- `validate_optimizer_settings`：校验优化器类型与待确认的 Muon 学习率；不构造模型、不分配优化器状态或更新参数。
- `partition_parameters`：仅将 Transformer 层内二维矩阵分给 Muon；嵌入、输入输出层、偏置及归一化交给 AdamW。
- `EqualRateMuon.__init__`：借助原生构造器检查二维矩阵和选项，显式保存本次更新不按长宽比缩放。
- `EqualRateMuon.direction`：读取梯度与已累计的动量，计算方向和等值学习率，不改动模型、缓冲或调度。
- `EqualRateMuon.step`：对所有二维形状使用同一步调度值做衰减和更新，动量公式沿用 PyTorch Muon。
- `MuonWithAdamW.__init__`：按明确配置建立原生 Muon 和辅助 AdamW，保留参数名以核验保存与恢复的分组。
- `MuonWithAdamW.step`：执行一次协调更新；GradScaler 在调用本方法前已对两组一起检查非有限梯度。
- `MuonWithAdamW.state_dict`：保存两种算法各自的状态、格式版本及参数名，禁止误当作旧 AdamW 状态恢复。
- `MuonWithAdamW.load_state_dict`：只恢复同模型同分组的联合优化器状态，并重新连接调度和 AMP 所用的参数组。
- `build_joint_optimizer`：按配置选择联合 Muon 或历史 AdamW；历史配置缺少类型时保持原有算法。

## joint_transformer.py

位置：`learning/src/joint_transformer.py`。

实现当前路线一的共享 Transformer，通过文本交叉注意力预测目标、步数和视觉动作联合流。

[查看代码原文](../../src/joint_transformer.py)

直接依赖：`learning/src/instruction.py`、`learning/src/rotary_spatial.py`、`learning/src/route_one_subgoals.py`、`learning/src/world_model.py`。

被这些项目模块导入：`learning/scripts/check_holding_conditioned_transformer.py`、`learning/scripts/check_rope2d_muon.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/train_route_one.py`、`learning/src/holding_conditioned_transformer.py`、`learning/src/route_one_flow.py`。

函数入口：

- `JointInstructionTransformer.__init__`：建立文本交叉注意力与可选空间旋转层；历史配置默认learned，新配置显式选择rope2d。
- `JointInstructionTransformer.forward`：校验词掩码和批次对应关系，使用文本作为交叉注意力上下文处理输入序列。
- `GoalConditionedJointTransformer.__init__`：建立视觉、状态、动作投影和位置编码，以及目标、步数、联合流的输出层。
- `GoalConditionedJointTransformer.visual_tokens`：投影视觉格子；只有历史编码分支叠加旧位置表，RoPE 分支留待注意力旋转。
- `GoalConditionedJointTransformer.spatial_positions`：按相机特征的行优先顺序给出(x,y)，每帧末尾的状态／动作／查询用(-1,-1)标记。
- `GoalConditionedJointTransformer.join_spatial_positions`：拼接同次注意力的空间位置，禁止把缺失的 RoPE 位置静默当成普通令牌。
- `GoalConditionedJointTransformer.finish_history`：在原时间编码之后用匹配的空间位置处理历史，供原模型和持物接入模型共用。
- `GoalConditionedJointTransformer.encode_history`：编码八帧真实观测和此前已执行动作，保留时间与空间位置，并通过交叉注意力读取指令。
- `GoalConditionedJointTransformer.predict_goal`：从当前观测对应的空间格子表示预测下一目标画面的特征，返回逐格子向量。
- `GoalConditionedJointTransformer.predict_steps`：结合历史和传入目标预测剩余步数类别；最后一类表示超过三十二步。
- `GoalConditionedJointTransformer.predict_joint_velocity`：在历史、目标、长度和流时间条件下，同时预测未来视觉与动作的流速度，屏蔽补齐步。
- `GoalConditionedJointTransformer.encode_observation_batch`：把训练或评估批次中的真实历史、动作、指令和掩码接到统一的历史编码接口。
- `GoalConditionedJointTransformer.forward`：组织监督训练前向传播；步数和联合流使用示教目标，部署时由调用方传入模型自产目标。

## reactive_recovery_teacher.py

位置：`learning/src/reactive_recovery_teacher.py`。

修复离线补抓老师的物体位姿更新与真实持物门控；不训练、不读取未来模型预测。

[查看代码原文](../../src/reactive_recovery_teacher.py)

直接依赖：`learning/src/recovery_teacher.py`、`learning/src/route_one_subgoals.py`。

被这些项目模块导入：`learning/scripts/check_recovery_teacher.py`、`learning/scripts/retest_recovery_teacher.py`。

函数入口：

- `object_relative_goal`：保留示教中手相对碗的位置与朝向，把目标刚体变换到当前碗上。
- `pose_span`：按原3毫米判据计算最近观测中碗位置最大两两距离，不新增角度门槛。
- `first_close_action`：取成功示教第一次从开爪进入合爪的动作，接近锚点由真实事件给出。
- `TransportGuard.__init__`：初始没有搬运许可，只有实际确认能打开许可。
- `TransportGuard.enter`：当前帧未确认持物就拒绝进入搬运，不能按参考时间提前放行。
- `TransportGuard.check`：搬运中灰区继续保留证据；明确空手且未放盘时拒绝再发搬运动作。
- `execute_goal`：执行可审计的绝对目标，目标只记录到audit，不进入模型观测。
- `static_connection`：按原成功示教速度连接一个静态安全目标，全程张爪。
- `live_grasp_goal`：接近每步重新读取当前碗位置和朝向，计算示教合爪前真实末端对应的目标。
- `dynamic_connection`：接近途中持续更新物体目标；插值步数从当前距离与原示教速度计算。
- `anchored_transport_goal`：从实际拿稳时末端接续搬运，并逐渐回到示教放盘姿态，避免轻抬后目标跳回。
- `run_reactive_teacher`：重新定位试抓，真实确认后才搬运；未抓住时结束该例，不增加自动重试。

## recovery_joint_data.py

位置：`learning/src/recovery_joint_data.py`。

接入经过验收的补抓教材：旧错误动作只保留为历史，只有老师动作参与目标、步数与联合流监督。

[查看代码原文](../../src/recovery_joint_data.py)

直接依赖：`learning/src/holding_data.py`、`learning/src/holding_joint_data.py`、`learning/src/joint_data.py`、`learning/src/wm_data.py`。

被这些项目模块导入：`learning/scripts/check_recovery_training.py`、`learning/scripts/finetune_route_one_holding.py`。

函数入口：

- `check_supervised_windows`：逐窗核对起点到目标之间全部动作均获准监督，且每个老师动作恰好有一个训练起点。
- `load_recovery_sampler`：读取独立缓存与唯一现场身份；仿真真值文件不在此函数的读取范围内。
- `CombinedTrainingSampler.__init__`：保留两个独立缓存，合并窗口索引；不同分支不会共享历史或跨轨迹取动作。
- `CombinedTrainingSampler.batch`：分别取样后恢复请求顺序；变长未来补零到本批最大长度，不改变有效步掩码。
- `attach_recovery`：按明确配置附加补抓窗口；原10条开发验证与旧43条训练窗口逐值保持原样。

## recovery_teacher.py

位置：`learning/src/recovery_teacher.py`。

将完整成功示教的末端目标位姿移到补抓现场，严格分离老师动作标签与离线物体真值。

[查看代码原文](../../src/recovery_teacher.py)

被这些项目模块导入：`learning/scripts/check_recovery_teacher.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/retest_recovery_teacher.py`、`learning/src/reactive_recovery_teacher.py`。

函数入口：

- `OscScaling.from_controller`：读取运行中控制器的实际范围；拒绝变阻抗或绝对位姿接口。
- `OscScaling.physical_delta`：按robosuite原公式把归一化六维动作换成米／弧度，并裁到原范围。
- `OscScaling.normalized_delta`：反解同一原生缩放，裁剪后返回合法的六维增量命令。
- `OscScaling.as_dict`：导出实际控制范围，便于复现且不修改环境参数。
- `reference_goals`：还原每条示教动作设定的绝对末端目标；零旋转命令沿用上次姿态目标。
- `pose_action`：用当前实际末端观测追踪绝对目标，并反解原生OSC增量；夹爪保持显式开／合。
- `demonstration_speed`：从参考示教取非零逐步位移／转角中位数；没有旋转时退回原生旋转范围。
- `interpolate_poses`：用示教速度连接两个位姿；返回不含起点、含终点的平移与旋转序列。
- `transplanted_goals`：抓取前跟随现场碗偏移，持物后逐步换成盘子偏移；两端来自真实成功模板。
- `supervision_mask`：只有整条老师样片验收通过时才允许老师动作作标签；失败历史始终不监督。
- `learner_arrays`：按白名单构造候选模型数据，不接受物体坐标、接触、阶段真值或成功标记。

## rotary_spatial.py

位置：`learning/src/rotary_spatial.py`。

为视觉格子的自注意力 Q/K 实现横纵轴 2D RoPE，保留非视觉令牌与文本交叉注意力。

[查看代码原文](../../src/rotary_spatial.py)

被这些项目模块导入：`learning/scripts/check_rope2d_muon.py`、`learning/src/joint_transformer.py`。

函数入口：

- `rotate_spatial_2d`：旋转[B,头,令牌,头宽]的横纵通道；[令牌,2]中(-1,-1)表示不旋转的非视觉令牌。
- `SpatialRoPEDecoderLayer.__init__`：构造与原层同名的注意力、归一化和前馈参数，要求 batch_first 与前置归一化。
- `SpatialRoPEDecoderLayer.spatial_attention`：投影 Q/K/V、旋转视觉 Q/K，再以原掩码执行缩放点积注意力；V 不旋转。
- `SpatialRoPEDecoderLayer.forward`：依次执行空间自注意力、原有文本交叉注意力与前馈层，保留原残差和丢弃率。

## route_one_flow.py

位置：`learning/src/route_one_flow.py`。

计算路线一目标、步数和联合流匹配损失，并从噪声联合采样未来视觉特征与动作。

[查看代码原文](../../src/route_one_flow.py)

直接依赖：`learning/src/joint_transformer.py`、`learning/src/route_one_subgoals.py`、`learning/src/world_model.py`。

被这些项目模块导入：`learning/scripts/check_dual_view.py`、`learning/scripts/check_recovery_training.py`、`learning/scripts/check_rope2d_muon.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/preflight_route_one_holding.py`、`learning/scripts/prepare_fresh_stage_one.py`、`learning/scripts/route_one_holding_runner.py`、`learning/scripts/train_route_one.py`。

函数入口：

- `masked_step_mse`：先对每个有效控制步的特征维求均方误差，再按有效步数平均，排除补齐位置。
- `visual_losses`：计算固定和腕部的等权均值，单视角沿用原公式。分项只供日志使用。
- `supervised_losses`：计算目标特征 MSE 和步数交叉熵；联合阶段增加视觉与动作流速度的掩码 MSE。
- `sample_joint_flow`：从高斯噪声用 Euler 积分联合生成未来视觉和标准化动作，输出有效步掩码。

## route_one_subgoals.py

位置：`learning/src/route_one_subgoals.py`。

从完整示教标记中间目标、实际松爪和安全撤离，并保证监督延伸到末帧。

[查看代码原文](../../src/route_one_subgoals.py)

被这些项目模块导入：`learning/scripts/audit_recovery_sources.py`、`learning/scripts/check_route_one_complete_execution.py`、`learning/scripts/check_route_one_release_subgoals.py`、`learning/scripts/check_route_one_subgoal_coverage.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/diagnose_fresh_stage_one.py`、`learning/scripts/eval_fresh_stage_one.py`、`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/eval_route_one_placement_duration.py`、`learning/scripts/eval_route_one_placement_goals.py`、`learning/scripts/eval_route_one_placement_loop.py`、`learning/scripts/prepare_recovery_training.py`、`learning/scripts/prepare_route_one_recovery_review.py`、`learning/scripts/prepare_route_one_subgoals.py`、`learning/scripts/route_one_holding_runner.py`、`learning/scripts/train_route_one.py`、`learning/scripts/verify_recovery_expansion.py`、`learning/src/holding_conditioned_transformer.py`、`learning/src/holding_observation.py`、`learning/src/joint_data.py`、`learning/src/joint_transformer.py`、`learning/src/reactive_recovery_teacher.py`、`learning/src/route_one_flow.py`。

函数入口：

- `select_subgoals`：标记持续变化与环境成功的中间目标，并以完整示教末帧作为最后目标。
- `select_release_subgoals`：从完整回放确认实际松爪及稳定撤离，返回目标与未确认原因。
- `merge_subgoal_candidates`：按真实帧号合并目标；同时完成多项技能时保留多条原因而不制造假帧。

## run_monitor.py

位置：`learning/src/run_monitor.py`。

记录训练与评估指标、运行状态和队列控制请求，供监视服务读取。

[查看代码原文](../../src/run_monitor.py)

被这些项目模块导入：`learning/scripts/audit_recovery_expansion.py`、`learning/scripts/collect_holding_challenge.py`、`learning/scripts/collect_holding_contacts.py`、`learning/scripts/collect_holding_wrist_views.py`、`learning/scripts/collect_recovery_expansion.py`、`learning/scripts/collect_recovery_teacher_pilot.py`、`learning/scripts/eval_bc_closed_loop.py`、`learning/scripts/eval_fresh_stage_one.py`、`learning/scripts/eval_grasp_keypoints.py`、`learning/scripts/eval_holding_judge.py`、`learning/scripts/eval_recovery_finetune.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_complete_tasks.py`、`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/eval_wm.py`、`learning/scripts/finetune_route_one_holding.py`、`learning/scripts/monitor_server.py`、`learning/scripts/prepare_holding_wrist_features.py`、`learning/scripts/retest_recovery_teacher.py`、`learning/scripts/run_grasp_policy_pilot.py`、`learning/scripts/train_holding_judge.py`、`learning/scripts/train_route_one.py`、`learning/scripts/train_wm.py`。

函数入口：

- `RunLogger.__init__`：resume=True：接着上次暂停的运行写（保留旧曲线）；elapsed 是暂停前已经用掉的秒数，current 是暂停时的进度，
- `RunLogger.progress`：记录当前进度、总步数及可选的运行说明。
- `RunLogger.log`：追加一条带时间和训练步数的指标记录，供网页绘制曲线。
- `RunLogger.update_meta`：合并运行元信息并写回监视文件。
- `RunLogger.finish`：记录结束状态与结果字段，标明本次运行已结束。
- `register_queue`：pid：队列脚本自己的进程号（网页据此判断队列还在不在跑）；cmd / cwd / log：网页“继续”按钮重新启动队列用的命令、目录、日志。
- `update_queue`：更新指定训练队列的运行状态和附加字段。
- `control_path`：返回指定队列的控制请求文件位置。
- `request_pause`：写入立即暂停或当前任务后暂停的请求，供训练进程轮询。
- `clear_pause`：清除指定队列已有的暂停请求。
- `pause_requested`：当前有没有暂停请求：返回 "now" / "after_current" / None。queue 不给就用环境变量 RUN_MONITOR_QUEUE。

## wm_data.py

位置：`learning/src/wm_data.py`。

加载 D4 空间特征缓存，组装回放序列、标准化数据并采样带有效掩码的时间窗口。

[查看代码原文](../../src/wm_data.py)

被这些项目模块导入：`learning/scripts/check_diffusion_sampler.py`、`learning/scripts/check_holding_judge.py`、`learning/scripts/check_holding_runtime.py`、`learning/scripts/check_wm.py`、`learning/scripts/diag_diffusion_rollout.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_placement_loop.py`、`learning/scripts/eval_wm.py`、`learning/scripts/prepare_route_three_data.py`、`learning/scripts/sweep_diffusion_tmax.py`、`learning/scripts/train_route_one.py`、`learning/scripts/train_wm.py`、`learning/src/holding_data.py`、`learning/src/joint_data.py`、`learning/src/recovery_joint_data.py`。

函数入口：

- `Normalizer.__init__`：保存视觉缩放系数和训练集状态／动作统计量，供统一归一化与还原使用。
- `Normalizer.fit`：只由指定训练序列拟合状态与动作统计量，夹爪维不做尺度标准化。
- `Normalizer.state_dict`：把标准化统计量导出为可保存和复用的状态字典。
- `Normalizer.from_state_dict`：从权重文件中的标准化状态恢复配置。
- `Normalizer.to_torch`：将标准化参数转换到指定设备的浮点张量。
- `load_store`：加载空间特征、状态、动作缓存与序列索引，返回数组及元数据。
- `build_sequences`：返回序列列表：rows（帧在 store 里的行号）、intent（每步动作是不是示教）、task、元信息。
- `window_list`：按序列长度和历史要求枚举窗口起点，禁止跨序列取样。
- `WindowSampler.__init__`：缓存序列数组、任务编号与采样起点，并准备设备上的标准化张量。
- `WindowSampler.batch`：按窗口编号读取并标准化数据，同时提供帧、转移和历史的有效位置掩码。
- `make_normalizer`：只用训练分区的帧（每帧一次）。next_ok：同一条轨迹里相邻的两帧（算 delta 用）。

## world_model.py

位置：`learning/src/world_model.py`。

实现历史 WM v1 的空间视觉编码、因果 Transformer 和意图／动力学头；当前路线一复用其维度约定与空间编码器。

[查看代码原文](../../src/world_model.py)

被这些项目模块导入：`learning/scripts/check_diffusion_sampler.py`、`learning/scripts/check_wm.py`、`learning/scripts/diag_diffusion_rollout.py`、`learning/scripts/eval_route_one_closed_loop.py`、`learning/scripts/eval_route_one_paired_grasp.py`、`learning/scripts/eval_route_one_placement_duration.py`、`learning/scripts/eval_route_one_placement_goals.py`、`learning/scripts/train_wm.py`、`learning/src/holding_observation.py`、`learning/src/joint_transformer.py`、`learning/src/route_one_flow.py`。

函数入口：

- `block_causal_mask`：(L, L) 布尔矩阵，True = 不许看。L = 1 + 18·n_steps。
- `positions`：各类 token 在序列里的下标：img (n,16)、state (n,)、act (n,)。
- `mlp`：按输入、隐藏和输出维度构建两层感知机。
- `cosine_alpha_bar`：t ∈ [0,1] → ᾱ(t)（余弦噪声表，Nichol & Dhariwal 2021）。
- `timestep_embedding`：将扩散时间编码成正余弦向量，作为动力学头的时间条件。
- `FrameDenoiser.__init__`：构建逐空间格子的条件去噪网络及扩散时间投影。
- `FrameDenoiser.forward`：把带噪视觉、条件表示和时间嵌入相加，预测每个格子的噪声分量。
- `FrameDenoiser.loss`：采样扩散噪声层级并计算噪声预测损失，保持历史训练的加权约定。
- `FrameDenoiser.sample`：DDIM（η = 0）：从纯噪声出发，从 t = tmax 走 steps 步到 t = 0。随机性只来自起始噪声。
- `WorldModel.__init__`：按历史变体建立空间位置编码、因果 Transformer、意图和动力学输出头。
- `WorldModel.encode`：feats (B,n,16,128)、states (B,n,8)、actions (B,n,7)、task (B,) → 隐向量 h (B,L,d)。n ≤ max_steps。
- `WorldModel.heads`：从 h 读出：意图 (B,n,7)、动力学条件 cond_img (B,n,16,2d)、下一步状态 (B,n,8)。
- `WorldModel.img_from_cond`：动力学头的画面输出：mse 直接回归；diffusion 采样一次。target = delta 时加回当前帧。
- `WorldModel.loss`：教师强制：一次前向，所有位置同时算损失。batch 来自 wm_data.WindowSampler。
- `WorldModel.rollout`：给定上下文（feats (B,h,16,128)、states (B,h,8)、actions_ctx (B,h−1,7)：上下文里已经执行过的动作），
