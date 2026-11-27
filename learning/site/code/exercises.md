# 练习、检查器与参考答案

[返回代码导览](overview.md)

这是独立学习材料，不进入正式训练。题目让你手写，check_ 开头的检查器核对结果，_answers 结尾的文件提供参考实现。未完成题目的 NotImplementedError 是练习占位，不能当成项目故障或自动补成答案。notes/ 是知识点正文，不是执行代码。

例如 Flow Matching 这一组：

- `flow_matching_basics.py`：你要填写的六道题，练插值、目标速度、Euler 积分、时序配对、动作前缀和抬起确认。
- `check_flow_matching_basics.py`：运行既有边界用例，检查你的实现；不会拿这些题目训练机械臂。
- `flow_matching_basics_answers.py`：相同函数名的参考实现，可在自己完成后对照。
- `notes/concept-flow-matching.md`：解释知识点和计算过程的学习笔记。

## alignment_basics.py

位置：`learning/exercises/alignment_basics.py`。

配套练习：D1 示教与仿真的对齐审计（重放、时间对齐、初始状态匹配、确定性、耗时估算）——6 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/alignment_basics.py)

函数入口：

- `r01_traj_error_cm`：【R01 轨迹误差】sim_pos 形状 (n1, 3)，demo_pos 形状 (n2, 3)，单位米。只比较共同长度 n = min(n1, n2) 的前 n 步，
- `r02_expand_actions`：【R02 展开动作】actions 形状 (L, 7)。返回每个动作**连续**执行 repeat 次后的序列，形状 (L*repeat, 7)。
- `r03_frames_from_sim`：【R03 按帧对齐】sim_states 形状 (T+1, d)：仿真第 0 步（初始）到执行了 T 步之后的状态。动作按 repeat 展开执行，
- `r04_nearest_with_ratio`：【R04 最近邻与模糊度】dists 形状 (K,)，K ≥ 2：一个查询到 K 个候选的距离。返回一个元组
- `r05_max_pairwise_gap_cm`：【R05 确定性】runs 是若干次重放的末端轨迹组成的列表，每个形状 (T_i, 3)，单位米，长度可能不同。
- `r06_branch_hours`：【R06 耗时估算】为了确定性，每条分支都要：reset → 设初始状态 → 重放 prefix_steps 步到分支点 → 执行 chunk_steps 步。

## alignment_basics_answers.py

位置：`learning/exercises/alignment_basics_answers.py`。

alignment_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。

[查看代码原文](../../exercises/alignment_basics_answers.py)

函数入口：

- `r01_traj_error_cm`：参考实现：sim_pos 形状 (n1, 3)，demo_pos 形状 (n2, 3)，单位米。只比较共同长度 n = min(n1, n2) 的前 n 步，
- `r02_expand_actions`：参考实现：actions 形状 (L, 7)。返回每个动作**连续**执行 repeat 次后的序列，形状 (L*repeat, 7)。
- `r03_frames_from_sim`：参考实现：sim_states 形状 (T+1, d)：仿真第 0 步（初始）到执行了 T 步之后的状态。动作按 repeat 展开执行，
- `r04_nearest_with_ratio`：参考实现：dists 形状 (K,)，K ≥ 2：一个查询到 K 个候选的距离。返回一个元组
- `r05_max_pairwise_gap_cm`：参考实现：runs 是若干次重放的末端轨迹组成的列表，每个形状 (T_i, 3)，单位米，长度可能不同。
- `r06_branch_hours`：参考实现：为了确定性，每条分支都要：reset → 设初始状态 → 重放 prefix_steps 步到分支点 → 执行 chunk_steps 步。

## baselines_basics.py

位置：`learning/exercises/baselines_basics.py`。

d2-h6 配套练习：一步预测基线（复制 / 线性残差回归）里的核心知识点，拆成 14 道代码小题 + 10 道选择题。

[查看代码原文](../../exercises/baselines_basics.py)

函数入口：

- `b01_transition_rows`：【B01 单步转移的行号】多个 episode 的行首尾相接放在一张表里，lengths 是每个 episode 的长度（按表里的顺序）。
- `b02_standardize_with_train`：【B02 只用训练集的统计量做标准化】train、other 都是形状 (n, D) 的数组（other 比如是验证集）。
- `b03_unstandardize`：【B03 标准化的逆运算】已知 y = (x - mean) / (std + eps)，求回 x。
- `b04_group_folds`：【B04 按 episode 分组的 K 折】episode 是长度 n 的整数数组，第 i 个元素是第 i 行所属的 episode 编号（编号不一定从 0 连续）。
- `b05_delta_target`：【B05 变化量目标】返回 nxt - cur（形状不变，不改动输入）。
- `b06_predict_next`：【B06 把预测的变化量加回去】返回预测的下一步 = cur + delta_hat（新数组，不改动输入）。
- `b07_mse_per_dim_sigma`：【B07 σ 单位的逐维均方误差】pred、true 形状 (n, D)，train_std 形状 (D,)（训练集里每一维自己的标准差）。
- `b08_ratio_of_means`：【B08 "比复制低多少"：均值之比】err_method、err_copy 是两个方法在各维上的 MSE（形状 (D,)）。
- `b09_ridge_fit`：【B09 岭回归的闭式解】X 形状 (n, p)，Y 形状 (n, q)，lam ≥ 0 是正则强度。
- `b10_ridge_predict`：【B10 用岭回归模型预测】model 是 b09_ridge_fit 返回的字典。返回 (X - xm) @ W + ym，形状 (n, q)。
- `b11_cv_pick_lambda`：【B11 在训练集内部选 λ】用"按 episode 分组"的 K 折交叉验证，从候选 lams（列表）里选出 λ。
- `b12_bootstrap_ratio`：【B12 按 episode 重抽样的区间】err_method、err_ref 是长度 n 的数组：每个转移上两个方法的误差；episode 是每行所属的 episode 编号。
- `b14_mini_pipeline`：【B14 迷你完整流程】cur_*：(n, D) 当前状态；a_*：(n, A) 动作；nxt_*：(n, D) 真实的下一步状态；_tr 是训练、_va 是验证。

## baselines_basics_answers.py

位置：`learning/exercises/baselines_basics_answers.py`。

baselines_basics.py 的参考答案。先自己做，再来对照。

[查看代码原文](../../exercises/baselines_basics_answers.py)

函数入口：

- `b01_transition_rows`：参考实现：多个 episode 的行首尾相接放在一张表里，lengths 是每个 episode 的长度（按表里的顺序）。
- `b02_standardize_with_train`：参考实现：train、other 都是形状 (n, D) 的数组（other 比如是验证集）。
- `b03_unstandardize`：参考实现：已知 y = (x - mean) / (std + eps)，求回 x。
- `b04_group_folds`：参考实现：episode 是长度 n 的整数数组，第 i 个元素是第 i 行所属的 episode 编号（编号不一定从 0 连续）。
- `b05_delta_target`：参考实现：返回 nxt - cur（形状不变，不改动输入）。
- `b06_predict_next`：参考实现：返回预测的下一步 = cur + delta_hat（新数组，不改动输入）。
- `b07_mse_per_dim_sigma`：参考实现：pred、true 形状 (n, D)，train_std 形状 (D,)（训练集里每一维自己的标准差）。
- `b08_ratio_of_means`：参考实现：err_method、err_copy 是两个方法在各维上的 MSE（形状 (D,)）。
- `b09_ridge_fit`：参考实现：X 形状 (n, p)，Y 形状 (n, q)，lam ≥ 0 是正则强度。
- `b10_ridge_predict`：参考实现：model 是 b09_ridge_fit 返回的字典。返回 (X - xm) @ W + ym，形状 (n, q)。
- `b11_cv_pick_lambda`：参考实现：用"按 episode 分组"的 K 折交叉验证，从候选 lams（列表）里选出 λ。
- `b12_bootstrap_ratio`：参考实现：err_method、err_ref 是长度 n 的数组：每个转移上两个方法的误差；episode 是每行所属的 episode 编号。
- `b14_mini_pipeline`：参考实现：cur_*：(n, D) 当前状态；a_*：(n, A) 动作；nxt_*：(n, D) 真实的下一步状态；_tr 是训练、_va 是验证。

## bc_basics.py

位置：`learning/exercises/bc_basics.py`。

d3-h2 配套练习：行为克隆（BC）策略的核心写法，拆成 9 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/bc_basics.py)

函数入口：

- `c01_mlp_param_count`：【C01 参数个数】一个 MLP：input_dim → [Linear(→hidden), ReLU] × n_hidden_layers → Linear(→out_dim)。返回它的参数总个数（Python int）。
- `c02_build_mlp`：【C02 搭 MLP】返回 nn.Sequential：[Linear(→hidden), ReLU] 重复 n_hidden_layers 次，最后接一个 Linear(→out_dim)。最后一层后面不加 ReLU。
- `c03_bc_loss`：【C03 连续动作与夹爪分开的损失】pred、target 形状 (B, 7)：前 6 维是连续动作，第 7 维（下标 6）是夹爪开关。
- `c04_action_scaling`：【C04 动作标准化的参数】mean、std 是长度 7 的训练集动作均值和标准差（列表或数组）。
- `c05_train_step`：【C05 一次训练更新】用 loss = F.mse_loss(model(x), y)，完成一次参数更新。返回 (loss, grad_norm)，都是 Python 浮点数：
- `c06_evaluate`：【C06 评估】batches 是 [(x, y), ...] 的列表（各批大小可以不同）。返回整个数据集上的平均 MSE（Python 浮点数，用 F.mse_loss(model(x), y)）。
- `c07_save_checkpoint`：【C07 保存 checkpoint】用 torch.save 把一个字典存到 path，字典有这些键：
- `c07_load_checkpoint`：【C07 重载 checkpoint（接着上一题）】用 torch.load(path, weights_only=True) 读取 c07_save_checkpoint 存的文件，
- `c08_seeded_loader`：【C08 可复现的 DataLoader】X、Y 是张量（第 0 维是样本数）。返回 DataLoader：每个 epoch 随机打乱，保留最后不满的一批，
- `c09_predict_action`：【C09 推理】obs 形状 (B, D) 的原始观测；obs_mean、obs_scale 形状 (D,)；act_mean、act_scale 形状 (A,)。返回原始单位的动作 (B, A)：

## bc_basics_answers.py

位置：`learning/exercises/bc_basics_answers.py`。

bc_basics.py 的参考答案。先自己做，再来对照。

[查看代码原文](../../exercises/bc_basics_answers.py)

函数入口：

- `c01_mlp_param_count`：参考实现：一个 MLP：input_dim → [Linear(→hidden), ReLU] × n_hidden_layers → Linear(→out_dim)。返回它的参数总个数（Python int）。
- `c02_build_mlp`：参考实现：返回 nn.Sequential：[Linear(→hidden), ReLU] 重复 n_hidden_layers 次，最后接一个 Linear(→out_dim)。最后一层后面不加 ReLU。
- `c03_bc_loss`：参考实现：pred、target 形状 (B, 7)：前 6 维是连续动作，第 7 维（下标 6）是夹爪开关。
- `c04_action_scaling`：参考实现：mean、std 是长度 7 的训练集动作均值和标准差（列表或数组）。
- `c05_train_step`：参考实现：用 loss = F.mse_loss(model(x), y)，完成一次参数更新。返回 (loss, grad_norm)，都是 Python 浮点数：
- `c06_evaluate`：参考实现：batches 是 [(x, y), ...] 的列表（各批大小可以不同）。返回整个数据集上的平均 MSE（Python 浮点数，用 F.mse_loss(model(x), y)）。
- `c07_save_checkpoint`：参考实现：用 torch.save 把一个字典存到 path，字典有这些键：
- `c07_load_checkpoint`：参考实现：用 torch.load(path, weights_only=True) 读取 c07_save_checkpoint 存的文件，
- `c08_seeded_loader`：参考实现：X、Y 是张量（第 0 维是样本数）。返回 DataLoader：每个 epoch 随机打乱，保留最后不满的一批，
- `c09_predict_action`：参考实现：obs 形状 (B, D) 的原始观测；obs_mean、obs_scale 形状 (D,)；act_mean、act_scale 形状 (A,)。返回原始单位的动作 (B, A)：

## branching_basics.py

位置：`learning/exercises/branching_basics.py`。

配套练习：D4 扰动分支（关键时刻、平移偏置、夹爪翻转、噪声的累积、前缀检查、抬起高度的基准）——6 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/branching_basics.py)

函数入口：

- `k01_gripper_keypoints`：【K01 关键时刻】actions：(L, 7) 示教动作，第 7 维（下标 6）是夹爪命令，> 0 表示闭合，≤ 0 表示张开。
- `k02_translate_bias`：【K02 平移偏置】想让末端在一个 16 步的动作块内沿 direction 方向偏 offset_cm 厘米。
- `k03_flip_window`：【K03 夹爪翻转】chunk：(n, 7) 动作块。把第 start .. start+length-1 步的夹爪命令（下标 6）取反，返回新数组；
- `k04_cumulative_std`：【K04 噪声累积】每一步给位置加一个噪声，n 步之后累积位移的标准差是多少？
- `k05_prefix_ok`：【K05 前缀检查】判断分支点 t 的前缀是否合理，返回 Python bool。
- `k06_lift_outcome`：【K06 抬起高度】bowl_z：(T,) 一条分支里碗的高度（米）；z_rest：碗落稳后放在桌上的高度。

## branching_basics_answers.py

位置：`learning/exercises/branching_basics_answers.py`。

branching_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。

[查看代码原文](../../exercises/branching_basics_answers.py)

函数入口：

- `k01_gripper_keypoints`：参考实现：actions：(L, 7) 示教动作，第 7 维（下标 6）是夹爪命令，> 0 表示闭合，≤ 0 表示张开。
- `k02_translate_bias`：参考实现：想让末端在一个 16 步的动作块内沿 direction 方向偏 offset_cm 厘米。
- `k03_flip_window`：参考实现：chunk：(n, 7) 动作块。把第 start .. start+length-1 步的夹爪命令（下标 6）取反，返回新数组；
- `k04_cumulative_std`：参考实现：每一步给位置加一个噪声，n 步之后累积位移的标准差是多少？
- `k05_prefix_ok`：参考实现：判断分支点 t 的前缀是否合理，返回 Python bool。
- `k06_lift_outcome`：参考实现：bowl_z：(T,) 一条分支里碗的高度（米）；z_rest：碗落稳后放在桌上的高度。

## check_alignment_basics.py

位置：`learning/exercises/check_alignment_basics.py`。

检查 alignment_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_alignment_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。

## check_baselines_basics.py

位置：`learning/exercises/check_baselines_basics.py`。

检查 baselines_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_baselines_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。
- `ref_ridge`：用不惩罚截距的岭回归计算检查器参考解。
- `ref_predict`：把参考线性系数应用到带截距的输入矩阵。
- `ref_pipeline`：按训练分区标准化、拟合并预测，作为完整练习流程的参考。
- `isint_array`：检查返回数组是否使用整数数据类型。

## check_bc_basics.py

位置：`learning/exercises/check_bc_basics.py`。

检查 bc_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_bc_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。
- `small_net`：固定随机种子构造检查用的小网络，保证不同实现输入相同。
- `close_params`：比较两个网络所有参数是否在既有误差容限内一致。
- `ref_step`：计算参考训练一步的损失与裁剪前梯度范数，供练习结果核对。

## check_branching_basics.py

位置：`learning/exercises/check_branching_basics.py`。

检查 branching_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_branching_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。

## check_closed_loop_basics.py

位置：`learning/exercises/check_closed_loop_basics.py`。

检查 closed_loop_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_closed_loop_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。

## check_data_audit_basics.py

位置：`learning/exercises/check_data_audit_basics.py`。

检查 data_audit_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_data_audit_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。
- `is_bool`：检查结果是否为 Python 或 NumPy 布尔值。

## check_encoder_probe_basics.py

位置：`learning/exercises/check_encoder_probe_basics.py`。

检查 encoder_probe_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_encoder_probe_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。
- `ref_ridge`：用不惩罚截距的岭回归计算检查器参考解。

## check_flow_matching_basics.py

位置：`learning/exercises/check_flow_matching_basics.py`。

检查 Flow Matching 与 DreamZero 练习，支持按题号和 --file 选择。

[查看代码原文](../../exercises/check_flow_matching_basics.py)

函数入口：

- `check_interpolation`：核对流匹配插值的端点、广播和中间时刻结果。
- `check_velocity`：核对数据减噪声的目标速度及输入不被修改。
- `check_euler`：用已知速度场核对 Euler 采样更新和积分次数。
- `check_pairing`：核对未来动作与执行后观测的配对和回合边界。
- `check_prefix`：核对只执行动作块前缀时的长度和边界处理。
- `check_lift`：核对手先抬起、碗跟随及连续确认的练习判定。
- `main`：加载指定练习实现，运行所选检查并返回整体通过状态。

## check_latent_basics.py

位置：`learning/exercises/check_latent_basics.py`。

检查 latent_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_latent_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。
- `ref_kl`：按离散概率分布计算参考 KL 散度，用于核对练习结果。
- `ref_lambda`：从末尾向前计算参考的 λ 回报，核对终止和折扣处理。

## check_overfit_basics.py

位置：`learning/exercises/check_overfit_basics.py`。

检查 overfit_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_overfit_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。
- `is_bool`：检查结果是否为 Python 或 NumPy 布尔值。

## check_splits_basics.py

位置：`learning/exercises/check_splits_basics.py`。

检查 splits_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_splits_basics.py)

直接依赖：`learning/src/data_windows.py`。

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。
- `is_bool`：检查结果是否为 Python 或 NumPy 布尔值。
- `real_files`：读项目里真实冻结的划分与统计；读不到就返回 None（对应检查项会跳过）。

## check_torch_basics.py

位置：`learning/exercises/check_torch_basics.py`。

检查 torch_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_torch_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `close`：按指定绝对和相对容差比较结果与参考值。

## check_training_basics.py

位置：`learning/exercises/check_training_basics.py`。

检查 training_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_training_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。
- `num_eq`：在既有容差内比较两个数值。

## check_wm_basics.py

位置：`learning/exercises/check_wm_basics.py`。

检查 wm_basics.py 里的练习题，并告诉你没过的原因。

[查看代码原文](../../exercises/check_wm_basics.py)

函数入口：

- `exercise`：登记练习编号和标题，返回注册对应检查函数的装饰器。
- `check`：记录当前题的一项检查及提示；失败会影响该题最终结果。
- `info`：打印辅助说明，不改变当前题的通过状态。

## closed_loop_basics.py

位置：`learning/exercises/closed_loop_basics.py`。

配套练习：E1 闭环评估（状态约定、夹爪二值化、成功率的置信区间、种子间的均值与标准差、成功步数、配对比较）——6 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/closed_loop_basics.py)

函数入口：

- `v01_quat_to_axisangle`：【V01 四元数 → 轴角】q 是长度 4 的四元数，**robosuite 的顺序是 (x, y, z, w)**（w 在最后）。返回长度 3 的轴角向量：
- `v02_binarize_gripper`：【V02 夹爪二值化】g 是网络输出的夹爪值（标量或数组，连续值）。返回同形状的数组：> 0 的为 +1.0（闭合），其余为 −1.0（张开）。
- `v03_wilson_interval`：【V03 成功率的置信区间】n 个回合里成功 k 个。返回 (p, lo, hi)，都是 Python float：
- `v04_mean_std_over_seeds`：【V04 种子间的均值与标准差】rates 是每个训练种子的成功率列表（例如 [0.62, 0.55, 0.70]）。
- `v05_median_steps_success`：【V05 成功所需步数】steps、success 是等长的列表：每个回合用的步数、是否成功（0/1 或 True/False）。
- `v06_mcnemar_p`：【V06 配对比较】a_success、b_success 是两个策略在**同一批**（种子、任务、初始状态）上的结果（0/1），等长。

## closed_loop_basics_answers.py

位置：`learning/exercises/closed_loop_basics_answers.py`。

closed_loop_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。

[查看代码原文](../../exercises/closed_loop_basics_answers.py)

函数入口：

- `v01_quat_to_axisangle`：参考实现：q 是长度 4 的四元数，**robosuite 的顺序是 (x, y, z, w)**（w 在最后）。返回长度 3 的轴角向量：
- `v02_binarize_gripper`：参考实现：g 是网络输出的夹爪值（标量或数组，连续值）。返回同形状的数组：> 0 的为 +1.0（闭合），其余为 −1.0（张开）。
- `v03_wilson_interval`：参考实现：n 个回合里成功 k 个。返回 (p, lo, hi)，都是 Python float：
- `v04_mean_std_over_seeds`：参考实现：rates 是每个训练种子的成功率列表（例如 [0.62, 0.55, 0.70]）。
- `v05_median_steps_success`：参考实现：steps、success 是等长的列表：每个回合用的步数、是否成功（0/1 或 True/False）。
- `v06_mcnemar_p`：参考实现：a_success、b_success 是两个策略在**同一批**（种子、任务、初始状态）上的结果（0/1），等长。

## data_audit_basics.py

位置：`learning/exercises/data_audit_basics.py`。

d2-h2 配套练习：示教数据审计里用到的核心写法，拆成 7 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/data_audit_basics.py)

函数入口：

- `a01_stack_cells`：【A01 把"每格一个数组"的列叠成矩阵】column 是 pandas 的 Series，每个格子是一个形状 (D,) 的 numpy 数组（float32）。
- `a02_timestamps_ok`：【A02 时间戳检查】ts 是一维时间戳数组（可能是 float32）。返回 True 当且仅当：
- `a03_finite_in_range`：【A03 有限值 + 范围检查】a 是任意形状的浮点数组。返回 True 当且仅当：没有 NaN、没有 ±inf，并且所有数都在 [lo, hi] 之内（含两端）。
- `a04_gripper_summary`：【A04 夹爪取值统计】grip 是一维数组（夹爪动作）。返回字典：
- `a05_diag_corr`：【A05 逐维相关系数】a、b 形状都是 (N, D)。返回形状 (D,) 的数组：第 i 个数 = a 的第 i 列与 b 的第 i 列的皮尔逊相关系数。
- `a06_lagged_pairs`：【A06 滞后配对】a 形状 (L, D)：L 帧的动作；d 形状 (L-1, D)：L-1 个状态变化，d[j] = s_{j+1} - s_j。
- `a07_looks_like_delta`：【A07 动作是增量还是绝对位置】action、state 形状都是 (N, 3)（动作前 3 维、末端位置）。

## data_audit_basics_answers.py

位置：`learning/exercises/data_audit_basics_answers.py`。

data_audit_basics.py 的参考答案。先自己做，再来对照。

[查看代码原文](../../exercises/data_audit_basics_answers.py)

函数入口：

- `a01_stack_cells`：参考实现：column 是 pandas 的 Series，每个格子是一个形状 (D,) 的 numpy 数组（float32）。
- `a02_timestamps_ok`：参考实现：ts 是一维时间戳数组（可能是 float32）。返回 True 当且仅当：
- `a03_finite_in_range`：参考实现：a 是任意形状的浮点数组。返回 True 当且仅当：没有 NaN、没有 ±inf，并且所有数都在 [lo, hi] 之内（含两端）。
- `a04_gripper_summary`：参考实现：grip 是一维数组（夹爪动作）。返回字典：
- `a05_diag_corr`：参考实现：a、b 形状都是 (N, D)。返回形状 (D,) 的数组：第 i 个数 = a 的第 i 列与 b 的第 i 列的皮尔逊相关系数。
- `a06_lagged_pairs`：参考实现：a 形状 (L, D)：L 帧的动作；d 形状 (L-1, D)：L-1 个状态变化，d[j] = s_{j+1} - s_j。
- `a07_looks_like_delta`：参考实现：action、state 形状都是 (N, 3)（动作前 3 维、末端位置）。

## encoder_probe_basics.py

位置：`learning/exercises/encoder_probe_basics.py`。

配套练习：物体位置探针、空间特征、按通道标准化、微调 layer4、显存估算——拆成 7 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/encoder_probe_basics.py)

函数入口：

- `p01_ridge_probe`：【P01 岭回归探针】Xtr (n, d) 训练特征，Ytr (n, k) 训练标签（例如碗的 xyz），Xte (m, d) 测试特征，lam > 0。
- `p02_planar_error_cm`：【P02 平面误差】pred、true 形状 (n, 3)，单位米，顺序 x, y, z。返回形状 (n,) 的数组：每个样本在**水平面**（只看 x、y）上的
- `p03_per_channel_stats`：【P03 按通道统计】F 形状 (N, C, H, W)：N 个样本、C 个通道、H×W 个格子。返回 (mean, std) 两个形状都是 (C,) 的数组：
- `p04_count_near_constant`：【P04 数“近似常数”的维度】Ftr 形状 (n, d) 的训练特征。返回 Python int：训练集上标准差小于 thr 的维度个数。
- `p05_conv1x1`：【P05 1×1 卷积】x 形状 (N, C, H, W)，W 形状 (K, C)，b 形状 (K,)。返回 (N, K, H, W)：
- `p06_train_vram_mb`：【P06 训练显存估算（不含激活值）】返回 Python 浮点数，单位 MB（1 MB = 1e6 字节）：
- `p07_param_groups`：【P07 分层学习率的参数分组】named 是 [(参数名, 是否可训练), ...] 的列表，例如

## encoder_probe_basics_answers.py

位置：`learning/exercises/encoder_probe_basics_answers.py`。

encoder_probe_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。

[查看代码原文](../../exercises/encoder_probe_basics_answers.py)

函数入口：

- `p01_ridge_probe`：参考实现：Xtr (n, d) 训练特征，Ytr (n, k) 训练标签（例如碗的 xyz），Xte (m, d) 测试特征，lam > 0。
- `p02_planar_error_cm`：参考实现：pred、true 形状 (n, 3)，单位米，顺序 x, y, z。返回形状 (n,) 的数组：每个样本在**水平面**（只看 x、y）上的
- `p03_per_channel_stats`：参考实现：F 形状 (N, C, H, W)：N 个样本、C 个通道、H×W 个格子。返回 (mean, std) 两个形状都是 (C,) 的数组：
- `p04_count_near_constant`：参考实现：Ftr 形状 (n, d) 的训练特征。返回 Python int：训练集上标准差小于 thr 的维度个数。
- `p05_conv1x1`：参考实现：x 形状 (N, C, H, W)，W 形状 (K, C)，b 形状 (K,)。返回 (N, K, H, W)：
- `p06_train_vram_mb`：参考实现：返回 Python 浮点数，单位 MB（1 MB = 1e6 字节）：
- `p07_param_groups`：参考实现：named 是 [(参数名, 是否可训练), ...] 的列表，例如

## flow_matching_basics.py

位置：`learning/exercises/flow_matching_basics.py`。

Flow Matching 与 DreamZero 练习。从线性路径到机器人动作块。

[查看代码原文](../../exercises/flow_matching_basics.py)

函数入口：

- `f01_interpolate`：F01 每条样本从 noise（t=0）走向 clean（t=1）。
- `f02_target_velocity`：F02 给出 F01 的直线路径在任意时刻的速度，返回形状与 clean 一致。
- `f03_euler_sample`：F03 从 t=0 走到 t=1，做 steps 次 Euler 更新，返回最后的状态。
- `d01_future_pairs`：D01 返回从当前时刻开始的两项监督目标（未来帧，实际动作）。
- `d02_action_prefix`：D02 从一个动作计划拿实际先执行的前缀。
- `d03_confirm_lift`：D03 返回试抬第一次得到确认的观测下标。若未确认，返回 None。

## flow_matching_basics_answers.py

位置：`learning/exercises/flow_matching_basics_answers.py`。

Flow Matching 与 DreamZero 练习的参考答案。

[查看代码原文](../../exercises/flow_matching_basics_answers.py)

函数入口：

- `f01_interpolate`：参考实现：F01 每条样本从 noise（t=0）走向 clean（t=1）。
- `f02_target_velocity`：参考实现：F02 给出 F01 的直线路径在任意时刻的速度，返回形状与 clean 一致。
- `f03_euler_sample`：参考实现：F03 从 t=0 走到 t=1，做 steps 次 Euler 更新，返回最后的状态。
- `d01_future_pairs`：参考实现：D01 返回从当前时刻开始的两项监督目标（未来帧，实际动作）。
- `d02_action_prefix`：参考实现：D02 从一个动作计划拿实际先执行的前缀。
- `d03_confirm_lift`：参考实现：D03 返回试抬第一次得到确认的观测下标。若未确认，返回 None。

## latent_basics.py

位置：`learning/exercises/latent_basics.py`。

概念配套练习：编码器／解码器／隐状态，以及"在世界模型想象里训练策略"，拆成 5 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/latent_basics.py)

函数入口：

- `l01_reconstruction_mse`：【L01 重建均方误差】x 是原观测，x_hat 是解码器还原出的观测，两者形状相同（可以是任意形状，例如 (N, 3, H, W) 的图像）。
- `l02_dead_dim_fraction`：【L02 死维度占比】features 形状 (n, d)：n 个样本、d 维特征。返回 Python 浮点数：在 n 个样本上标准差小于 tol 的"维度"所占的比例（0..1）。
- `l03_kl_categorical`：【L03 类别分布的 KL 散度】q、p 形状都是 (n, k)：n 行，每行是 k 个类别的概率（每行加起来为 1）。
- `l04_imagine_rollout`：【L04 在模型里想象一条轨迹】dynamics(s, a) → 下一个状态（这是世界模型，**不是**真实环境）；policy(s) → 动作；s0 是起始状态（一维数组）。
- `l05_lambda_returns`：【L05 λ-回报】rewards 长度 H（想象轨迹每一步的奖励 r_0..r_{H-1}）；values 长度 H+1（critic 对各状态的价值估计 v_0..v_H）。

## latent_basics_answers.py

位置：`learning/exercises/latent_basics_answers.py`。

latent_basics.py 的参考答案。先自己做，再来对照。

[查看代码原文](../../exercises/latent_basics_answers.py)

函数入口：

- `l01_reconstruction_mse`：参考实现：x 是原观测，x_hat 是解码器还原出的观测，两者形状相同（可以是任意形状，例如 (N, 3, H, W) 的图像）。
- `l02_dead_dim_fraction`：参考实现：features 形状 (n, d)：n 个样本、d 维特征。返回 Python 浮点数：在 n 个样本上标准差小于 tol 的"维度"所占的比例（0..1）。
- `l03_kl_categorical`：参考实现：q、p 形状都是 (n, k)：n 行，每行是 k 个类别的概率（每行加起来为 1）。
- `l04_imagine_rollout`：参考实现：dynamics(s, a) → 下一个状态（这是世界模型，**不是**真实环境）；policy(s) → 动作；s0 是起始状态（一维数组）。
- `l05_lambda_returns`：参考实现：rewards 长度 H（想象轨迹每一步的奖励 r_0..r_{H-1}）；values 长度 H+1（critic 对各状态的价值估计 v_0..v_H）。

## overfit_basics.py

位置：`learning/exercises/overfit_basics.py`。

d3-h3 配套练习：BC 过拟合小实验里用到的核心写法，拆成 8 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/overfit_basics.py)

函数入口：

- `o01_first_step_below`：【O01 第几步降到初始的 frac 倍以下】losses 是每一步的损失列表（第 1 个元素是第 1 步）。
- `o02_loss_curve_ok`：【O02 损失曲线是否正常】losses 是每一步的损失列表。返回 True 当且仅当：
- `o03_sign_accuracy`：【O03 夹爪的符号准确率】pred、true 是长度 n 的一维数组；true 里只有 -1 和 +1。
- `o04_clip_report`：【O04 裁剪报告】pred_raw 形状 (n, D)（还没有裁剪的预测）。返回字典：
- `o05_mae_over_std`：【O05 误差除以真实标准差】pred、true 形状 (n, D)。返回形状 (D,)：每一维 平均绝对误差 ÷ true 在这一维的标准差（np.std，ddof=0）。
- `o06_shift_labels`：【O06 标签错位一帧（对照实验）】Y 形状 (n, D) 是每一行的标签；episode 形状 (n,)，同一个 episode 的行是连续的一段。
- `o07_select_rows`：【O07 挑出选定 episode 的行】episode 是长度 n 的整数数组（每一行属于哪个 episode），chosen 是选定的 episode 编号列表。
- `o08_can_overfit`：【O08 "能不能把一个小 batch 背下来"】这是过拟合测试本身。要求：

## overfit_basics_answers.py

位置：`learning/exercises/overfit_basics_answers.py`。

overfit_basics.py 的参考答案。先自己做，再来对照。

[查看代码原文](../../exercises/overfit_basics_answers.py)

函数入口：

- `o01_first_step_below`：参考实现：losses 是每一步的损失列表（第 1 个元素是第 1 步）。
- `o02_loss_curve_ok`：参考实现：losses 是每一步的损失列表。返回 True 当且仅当：
- `o03_sign_accuracy`：参考实现：pred、true 是长度 n 的一维数组；true 里只有 -1 和 +1。
- `o04_clip_report`：参考实现：pred_raw 形状 (n, D)（还没有裁剪的预测）。返回字典：
- `o05_mae_over_std`：参考实现：pred、true 形状 (n, D)。返回形状 (D,)：每一维 平均绝对误差 ÷ true 在这一维的标准差（np.std，ddof=0）。
- `o06_shift_labels`：参考实现：Y 形状 (n, D) 是每一行的标签；episode 形状 (n,)，同一个 episode 的行是连续的一段。
- `o07_select_rows`：参考实现：episode 是长度 n 的整数数组（每一行属于哪个 episode），chosen 是选定的 episode 编号列表。
- `o08_can_overfit`：参考实现：这是过拟合测试本身。要求：

## splits_basics.py

位置：`learning/exercises/splits_basics.py`。

d2-h4 配套练习：按 episode 划分、窗口索引、只用训练集的统计量，拆成 7 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/splits_basics.py)

函数入口：

- `s01_split_by_episode`：【S01 任务内按 episode 划分】episodes 是某一个任务的 episode 编号列表（整数）。返回字典
- `s02_window_ok`：【S02 窗口是否合法】episode 是一维整数数组，第 i 个元素表示第 i 行属于哪个 episode（同一个 episode 的行是连续的一段）。
- `s03_n_windows`：【S03 窗口总数】lengths 是各个 episode 的长度列表。返回长度为 H 的窗口总数：每个 episode 有 max(0, L - H) 个窗口，加起来。
- `s04_train_only_stats`：【S04 只用训练集的统计量】x 形状 (N, D)，episode 形状 (N,) 是每一行所属的 episode，train_eps 是训练 episode 编号的列表。
- `s05_zero_variance_dims`：【S05 零方差维度】x 形状 (N, D)。返回 Python int 列表：标准差小于 tol 的列的下标（从小到大）。
- `s06_within_episode_deltas`：【S06 同 episode 内的变化量】state 形状 (N, D)，episode 形状 (N,)（同一个 episode 的行连续）。
- `s07_partition_checks`：【S07 分区检查】parts 是字典 {"train": [...], "val": [...], "test": [...]}（episode 编号列表），all_episodes 是全部 episode 编号列表。

## splits_basics_answers.py

位置：`learning/exercises/splits_basics_answers.py`。

splits_basics.py 的参考答案。先自己做，再来对照。

[查看代码原文](../../exercises/splits_basics_answers.py)

函数入口：

- `s01_split_by_episode`：参考实现：episodes 是某一个任务的 episode 编号列表（整数）。返回字典
- `s02_window_ok`：参考实现：episode 是一维整数数组，第 i 个元素表示第 i 行属于哪个 episode（同一个 episode 的行是连续的一段）。
- `s03_n_windows`：参考实现：lengths 是各个 episode 的长度列表。返回长度为 H 的窗口总数：每个 episode 有 max(0, L - H) 个窗口，加起来。
- `s04_train_only_stats`：参考实现：x 形状 (N, D)，episode 形状 (N,) 是每一行所属的 episode，train_eps 是训练 episode 编号的列表。
- `s05_zero_variance_dims`：参考实现：x 形状 (N, D)。返回 Python int 列表：标准差小于 tol 的列的下标（从小到大）。
- `s06_within_episode_deltas`：参考实现：state 形状 (N, D)，episode 形状 (N,)（同一个 episode 的行连续）。
- `s07_partition_checks`：参考实现：parts 是字典 {"train": [...], "val": [...], "test": [...]}（episode 编号列表），all_episodes 是全部 episode 编号列表。

## torch_basics.py

位置：`learning/exercises/torch_basics.py`。

d2-h5 配套练习：把"提取特征"这条流程里用到的 PyTorch / torchvision / NumPy 基本功拆成 19 道小题，每题只练一个点。

[查看代码原文](../../exercises/torch_basics.py)

函数入口：

- `e01_build_plain_resnet18`：【E01 调用，不是别名】返回一个随机初始化的 ResNet18 网络对象（不加载预训练权重，所以不需要联网）。
- `e02_replace_head`：【E02 换掉网络的最后一层】把 ResNet 的最后一层 net.fc 换成 Linear(512 → num_classes)，返回 net。
- `e03_make_feature_extractor`：【E03 取特征】返回一个"输入图像、输出 512 维特征"的 ResNet18（随机初始化，不加载预训练权重）。
- `e04_freeze`：【E04 冻结】把 net 变成"推理模式 + 全部参数冻结"，返回 net。
- `e05_count_trainable`：【E05 数参数】返回 net 里"可训练参数"的个数：把每个可训练参数张量的元素个数加起来（不是张量的个数）。
- `e06_forward_without_grad`：【E06 不记梯度地前向】返回 net(x)，但前向过程中不记录梯度（返回值的 requires_grad 为 False）。
- `e07_diff_alone_vs_in_batch`：【E07 BatchNorm 为什么依赖批】x 形状 (N,3,H,W)。返回一个 Python 浮点数：
- `e08_to_float01`：【E08 整数图变小数图】img 是 uint8 张量，取值 0..255。返回 float32 张量，取值 0..1，形状不变；不要改动 img 本身。
- `e09_hwc_to_nchw`：【E09 维度换位】img 形状 (H,W,3)（numpy、PIL 习惯的"高、宽、通道"）。
- `e10_normalize_channels`：【E10 逐通道归一化与广播】x 是形状 (N,3,H,W) 的 float32 张量；mean、std 各是 3 个数的元组（R、G、B 各一个）。
- `e11_resize`：【E11 缩放】x 是形状 (N,3,H,W) 的 float32 张量。返回形状 (N,3,size,size) 的张量。
- `e13_batch_ranges`：【E13 分批的起止下标】把 0..n-1 每 batch_size 个切成一批，返回 [(起, 止), ...]（左闭右开，最后一批可以不满）。
- `e14_apply_in_batches`：【E14 分批处理再拼回去】x 形状 (N, ...)。沿第 0 维每次切出 batch_size 个交给 fn 处理，
- `e15_frame_range`：【E15 浮点数与帧号】一个 episode 在整段视频里从时间 t0（秒）开始，共 length 帧，视频帧率为 fps。
- `e16_cosine`：【E16 余弦相似度】a、b 是两个等长的一维 float 张量（特征向量）。
- `e17_cosine_matrix`：【E17 两两余弦相似度】f 形状 (N,D)，每一行是一个特征向量。
- `e18_to_numpy_safe`：【E18 张量转 numpy】t 是 PyTorch 张量，可能带梯度（requires_grad=True），也可能在 GPU 上。
- `e19_save_then_load`：【E19 存取 npz】把 features（形状 (L,512) 的 float32 张量）和 frame_index（形状 (L,) 的整数 numpy 数组）

## torch_basics_answers.py

位置：`learning/exercises/torch_basics_answers.py`。

torch_basics.py 的参考答案。请先自己做、自己用检查器检查，做完或卡住很久了再来对照。

[查看代码原文](../../exercises/torch_basics_answers.py)

函数入口：

- `e01_build_plain_resnet18`：参考实现：返回一个随机初始化的 ResNet18 网络对象（不加载预训练权重，所以不需要联网）。
- `e02_replace_head`：参考实现：把 ResNet 的最后一层 net.fc 换成 Linear(512 → num_classes)，返回 net。
- `e03_make_feature_extractor`：参考实现：返回一个"输入图像、输出 512 维特征"的 ResNet18（随机初始化，不加载预训练权重）。
- `e04_freeze`：参考实现：把 net 变成"推理模式 + 全部参数冻结"，返回 net。
- `e05_count_trainable`：参考实现：返回 net 里"可训练参数"的个数：把每个可训练参数张量的元素个数加起来（不是张量的个数）。
- `e06_forward_without_grad`：参考实现：返回 net(x)，但前向过程中不记录梯度（返回值的 requires_grad 为 False）。
- `e07_diff_alone_vs_in_batch`：参考实现：x 形状 (N,3,H,W)。返回一个 Python 浮点数：
- `e08_to_float01`：参考实现：img 是 uint8 张量，取值 0..255。返回 float32 张量，取值 0..1，形状不变；不要改动 img 本身。
- `e09_hwc_to_nchw`：参考实现：img 形状 (H,W,3)（numpy、PIL 习惯的"高、宽、通道"）。
- `e10_normalize_channels`：参考实现：x 是形状 (N,3,H,W) 的 float32 张量；mean、std 各是 3 个数的元组（R、G、B 各一个）。
- `e11_resize`：参考实现：x 是形状 (N,3,H,W) 的 float32 张量。返回形状 (N,3,size,size) 的张量。
- `e13_batch_ranges`：参考实现：把 0..n-1 每 batch_size 个切成一批，返回 [(起, 止), ...]（左闭右开，最后一批可以不满）。
- `e14_apply_in_batches`：参考实现：x 形状 (N, ...)。沿第 0 维每次切出 batch_size 个交给 fn 处理，
- `e15_frame_range`：参考实现：一个 episode 在整段视频里从时间 t0（秒）开始，共 length 帧，视频帧率为 fps。
- `e16_cosine`：参考实现：a、b 是两个等长的一维 float 张量（特征向量）。
- `e17_cosine_matrix`：参考实现：f 形状 (N,D)，每一行是一个特征向量。
- `e18_to_numpy_safe`：参考实现：t 是 PyTorch 张量，可能带梯度（requires_grad=True），也可能在 GPU 上。
- `e19_save_then_load`：参考实现：把 features（形状 (L,512) 的 float32 张量）和 frame_index（形状 (L,) 的整数 numpy 数组）

## training_basics.py

位置：`learning/exercises/training_basics.py`。

d3-h4 配套练习：短训练里的"选 best、早停、吞吐记录、基线参照"，拆成 7 道代码小题 + 1 组选择题。

[查看代码原文](../../exercises/training_basics.py)

函数入口：

- `t01_select_best`：【T01 按验证损失选 best】val_by_step 是字典 {评估的步数: 验证损失}（损失可能是 NaN）。
- `t02_is_best_flags`：【T02 is_best 标记】losses 是按评估先后排列的验证损失列表。返回等长的 0/1 列表：第 i 个为 1 当且仅当
- `t03_early_stop_step`：【T03 早停】val_losses 是按评估先后排列的验证损失列表。早停规则：在某次评估之后，如果**连续 patience 次**评估
- `t04_epochs_covered`：【T04 更新次数与 epoch】返回 (updates_per_epoch, epochs)：
- `t05_throughput`：【T05 吞吐】返回字典 {"sec_per_update": 每次更新的秒数, "samples_per_sec": 每秒处理的样本数}，都是 Python 浮点数。
- `t06_baseline_loss`：【T06 "永远预测训练均值"的参照损失】Y_val 形状 (n, 7)：验证集的标准化标签（前 6 维是连续量，已用训练统计量标准化；第 7 维是夹爪）。
- `t07_skill_score`：【T07 相对基线降低了多少】返回 1 - model_loss / baseline_loss（Python 浮点数）：正数表示比基线好、数值就是降低的比例；0 表示持平；负数表示比基线还差。
- `t08_stopped_by`：【T08 先到哪个上限】训练有两个上限：更新次数和时间。返回字符串：

## training_basics_answers.py

位置：`learning/exercises/training_basics_answers.py`。

training_basics.py 的参考答案。先自己做，再来对照。

[查看代码原文](../../exercises/training_basics_answers.py)

函数入口：

- `t01_select_best`：参考实现：val_by_step 是字典 {评估的步数: 验证损失}（损失可能是 NaN）。
- `t02_is_best_flags`：参考实现：losses 是按评估先后排列的验证损失列表。返回等长的 0/1 列表：第 i 个为 1 当且仅当
- `t03_early_stop_step`：参考实现：val_losses 是按评估先后排列的验证损失列表。早停规则：在某次评估之后，如果**连续 patience 次**评估
- `t04_epochs_covered`：参考实现：返回 (updates_per_epoch, epochs)：
- `t05_throughput`：参考实现：返回字典 {"sec_per_update": 每次更新的秒数, "samples_per_sec": 每秒处理的样本数}，都是 Python 浮点数。
- `t06_baseline_loss`：参考实现：Y_val 形状 (n, 7)：验证集的标准化标签（前 6 维是连续量，已用训练统计量标准化；第 7 维是夹爪）。
- `t07_skill_score`：参考实现：返回 1 - model_loss / baseline_loss（Python 浮点数）：正数表示比基线好、数值就是降低的比例；0 表示持平；负数表示比基线还差。
- `t08_stopped_by`：参考实现：训练有两个上限：更新次数和时间。返回字符串：

## wm_basics.py

位置：`learning/exercises/wm_basics.py`。

配套练习：WM 第一版（交错序列、块因果注意力、意图标签掩码、分支窗口、“未来 = 现在”基线、反事实测试的两个指标）

[查看代码原文](../../exercises/wm_basics.py)

函数入口：

- `g01_can_attend`：【G01 块因果注意力】序列 = [任务] + 每一步的 [画面格 ×16, 状态, 动作]。判断“查询 token”能否看到“键 token”。
- `g02_token_positions`：【G02 token 下标】序列第 0 个是任务 token，之后每一步依次是 n_cells 个画面格、1 个状态、1 个动作。
- `g03_intent_mask`：【G03 意图标签掩码】一条分支序列 = 前缀（来源轨迹的前 t 个动作）+ 分支里的 n_branch_actions 个动作
- `g04_window_starts`：【G04 窗口起点】从长 seq_len 的序列里取长 T 的窗口，返回所有合法起点（升序 list）。
- `g05_copy_baseline`：【G05 “未来 = 现在”】feats：(L, D) 一条轨迹的特征。最笨的预测：往后 k 步的特征 = 现在的特征。
- `g06_match_accuracy`：【G06 配对辨认】同一个分支点（group 相同）有几条分支：pred[i] 是 WM 用分支 i 的动作预测的未来（展平成向量），
- `g07_pair_rank_acc`：【G07 成对排序正确率】同一个分支点（group 相同）里，取所有 (i, j) 对：label[i] = 1（碗真的被抬起来）、label[j] = 0。
- `g09_sample_error_split`：【G09 单次采样的误差拆开】samples：(R, D)，同一个输入采样 R 次得到的预测；target：(D,) 真实值。返回三个 float：
- `g10_x0_error_gain`：【G10 反推画面时的误差放大】扩散在噪声时刻 t：x_t = √ᾱ·x0 + √(1−ᾱ)·ε。模型预测噪声 ε̂，反推干净画面

## wm_basics_answers.py

位置：`learning/exercises/wm_basics_answers.py`。

wm_basics.py 的参考答案。先自己做，做完再对照。

[查看代码原文](../../exercises/wm_basics_answers.py)

函数入口：

- `g01_can_attend`：参考实现：序列 = [任务] + 每一步的 [画面格 ×16, 状态, 动作]。判断“查询 token”能否看到“键 token”。
- `g02_token_positions`：参考实现：序列第 0 个是任务 token，之后每一步依次是 n_cells 个画面格、1 个状态、1 个动作。
- `g03_intent_mask`：参考实现：一条分支序列 = 前缀（来源轨迹的前 t 个动作）+ 分支里的 n_branch_actions 个动作
- `g04_window_starts`：参考实现：从长 seq_len 的序列里取长 T 的窗口，返回所有合法起点（升序 list）。
- `g05_copy_baseline`：参考实现：feats：(L, D) 一条轨迹的特征。最笨的预测：往后 k 步的特征 = 现在的特征。
- `g06_match_accuracy`：参考实现：同一个分支点（group 相同）有几条分支：pred[i] 是 WM 用分支 i 的动作预测的未来（展平成向量），
- `g07_pair_rank_acc`：参考实现：同一个分支点（group 相同）里，取所有 (i, j) 对：label[i] = 1（碗真的被抬起来）、label[j] = 0。
- `g09_sample_error_split`：参考实现：samples：(R, D)，同一个输入采样 R 次得到的预测；target：(D,) 真实值。返回三个 float：
- `g10_x0_error_gain`：参考实现：扩散在噪声时刻 t：x_t = √ᾱ·x0 + √(1−ᾱ)·ε。模型预测噪声 ε̂，反推干净画面
