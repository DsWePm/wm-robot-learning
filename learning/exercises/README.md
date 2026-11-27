# 学习地图：知识点笔记 + 实操题

这里放的是**从项目里提炼出来、用来学习和复习（面试）的材料**。分工：项目里的代码和实验由我完成并验证，你负责学懂、练熟、能讲清楚。

每完成一个任务，都会新增一套材料，放在这里并登记到下面的表里：

| 部分 | 内容 |
|---|---|
| `notes/<任务>.md` | 知识点说明：这一步在干什么、知识点、实现思路、具体操作命令、**可能出问题的地方**、结果怎么说（含“不能这么说”）、**面试问答**、题目对照表、自检清单 |
| `<主题>.py` | 练习题：每题只练一个点，函数说明里有背景、例子、提示 |
| `check_<主题>.py` | 检查器：告诉你对不对、错在哪、往哪改。测试数据专门挑了“容易写错”的情形 |
| `<主题>_answers.py` | 参考答案：先自己做，再对照 |

> **复习、面试前先看总结**：[knowledge-summary.md](notes/knowledge-summary.md)（按主题整理全部知识点、我们的数字、经验和坑、面试速答；截至 2026-11-20）。项目进度见 [progress.md](../progress.md)。

## 联合生成与关键点

- [Flow Matching 从噪声到动作块](notes/concept-flow-matching.md) 从一个数字学速度目标、Euler 更新和扩散的关系。
- [DreamZero、动作块和关键点](notes/concept-dreamzero-keypoints.md) 读两条路线、时序、关键点和相关工作的策略输入。
- [六题代码练习](flow_matching_basics.py)、[检查器](check_flow_matching_basics.py)、[参考答案](flow_matching_basics_answers.py) 对应 F01–F03、D01–D03。用下文的统一运行方式，或在笔记里直接复制对应题号的命令。

## 学习地图

> 概念笔记（不对应某一个任务）也登记在下表里，按需要阅读。

| 任务 | 笔记 | 练习（题数） | 检查命令 | 说明 |
|---|---|---|---|---|
| d2-h2 示教数据审计 | [d2-h2-data-audit.md](notes/d2-h2-data-audit.md) | [data_audit_basics.py](data_audit_basics.py)（A01–A08，含 8 道选择题） | `check_data_audit_basics.py` | 数据集结构、审计查什么、时间戳与 NaN 陷阱、逐维相关、增量还是绝对、滞后配对的负下标陷阱、结论怎么写 |
| d2-h4 按 episode 划分、窗口、训练统计 | [d2-h4-splits-windows.md](notes/d2-h4-splits-windows.md) | [splits_basics.py](splits_basics.py)（S01–S08，含 8 道选择题） | `check_splits_basics.py` | 为什么按 episode、任务分层与 round 细节、窗口数 L−H、统计量泄漏、零方差的浮点陷阱、反向测试；S01/S03/S04 会复现项目里真实的划分与统计 |
| d2-h5 冻结视觉特征缓存 | [d2-h5-features.md](notes/d2-h5-features.md) | [torch_basics.py](torch_basics.py)（E01–E19） | `check_torch_basics.py` | PyTorch／torchvision 基本功、eval 与 BatchNorm、预处理与广播、分批、帧号与浮点数、npz |
| d2-h6 一步预测基线 | [d2-h6-baselines.md](notes/d2-h6-baselines.md) | [baselines_basics.py](baselines_basics.py)（B01–B14，含 10 道选择题） | `check_baselines_basics.py` | 基线与残差目标、只用训练集的标准化、岭回归、分组交叉验证选 λ、按 episode 的 bootstrap、串起来的迷你流程 |
| d3-h2 行为克隆（BC）策略与训练接口 | [d3-h2-bc-policy.md](notes/d3-h2-bc-policy.md) | [bc_basics.py](bc_basics.py)（C01–C10，含 10 道选择题） | `check_bc_basics.py` | BC 的局限（分布偏移、多峰）、MLP 与参数个数、夹爪原样的标准化、分项损失、训练一步的顺序、评估（eval＋no_grad＋加权）、checkpoint 与续训等价性、`weights_only` 陷阱、可复现的 DataLoader |
| d3-h3 BC 过拟合小实验 | [d3-h3-overfit-test.md](notes/d3-h3-overfit-test.md) | [overfit_basics.py](overfit_basics.py)（O01–O09，含 8 道选择题） | `check_overfit_basics.py` | 过拟合测试怎么做、能抓什么与抓不到什么（标签错位、随机标签的对照）、夹爪符号准确率、裁剪报告、误差除以真实标准差、训练拟合与闭环成功率的区别 |
| d3-h4 BC 短训练基线 | [d3-h4-bc-baseline.md](notes/d3-h4-bc-baseline.md) | [training_basics.py](training_basics.py)（T01–T09，含 8 道选择题） | `check_training_basics.py` | 训练／验证／测试各管什么、按验证损失选 best（NaN、并列、噪声）、早停、泛化差距、“永远预测训练均值”的参照、epoch 与吞吐、显存口径、停止条件 |
| 概念笔记：编码器／解码器／隐状态；WM 与策略的配合方式 | [concept-encoder-decoder-latent.md](notes/concept-encoder-decoder-latent.md)、[concept-wm-policy-coupling.md](notes/concept-wm-policy-coupling.md) | [latent_basics.py](latent_basics.py)（L01–L06，含 18 道选择题（含前瞻泄漏、联合还是分开训练）） | `check_latent_basics.py` | 编码器与解码器各做什么、重建损失与坍塌检查、后验／先验与 KL、三种配合方式（排序／预测当输入／想象里训练策略）、想象轨迹、λ-回报、model exploitation |
| 概念笔记：策略、评分头、语言条件、WM 的定位 | [concept-policy-scorer-language.md](notes/concept-policy-scorer-language.md) | （仅笔记；含自检清单与面试问答） | — | 策略／WM／评分头／编码器四个模块的输入输出对比、V 与 Q、评分头为什么需要失败数据、语言条件与“语义到动作”的现状 |
| 概念笔记：仿真观测、示教数据、实验设计与硬件 | [concept-sim-observations-and-design.md](notes/concept-sim-observations-and-design.md) | （仅笔记；含自检清单与面试问答） | — | 仿真的 32 个观测字段、特权信息、仿真与示教的四处不一致、硬件条件到设计选择、估计与实测的差距 |
| 概念笔记：世界模型在机器人操作里现在怎么用 | [concept-wm-in-robotics-landscape.md](notes/concept-wm-in-robotics-landscape.md) | （仅笔记；含自检清单、面试问答与来源） | — | 四类用法（规划、想象里训练、预测与动作联合、合成数据与策略评估）及代表工作、方式 2/3 的现状、没有统一标准、依据是二手摘要未核实 |
| 概念笔记：前瞻泄漏（含我们的实测） | [concept-foresight-leakage.md](notes/concept-foresight-leakage.md) | 选择题 q11–q17（在 latent_basics 里） | `check_latent_basics.py` | 数据泄漏 vs 泛化差距 vs 训练—部署不一致、逆动力学捷径、为什么普通验证抓不住、实测（用真实动作生成的前瞻验证好 20%、部署持平；差值形式 −59%）、检测清单、诚实前瞻为什么可能没增益 |
| 概念笔记：前瞻的四种做法 F1–F4、联合还是分开训练、固定还是自适应视野 | [concept-foresight-design-choices.md](notes/concept-foresight-design-choices.md) | 选择题 q11–q18（在 latent_basics 里） | `check_latent_basics.py` | 隐状态当输入／无动作显式前瞻／动作条件迭代／一体模型的大白话与泄漏风险、文献里联合与分开两种都有、按不确定性调整视野的办法（来源为二手摘要，未核实） |
| 概念笔记：物体位置在哪里、显式检测物体、按误差触发重新预测 | [concept-object-info-and-replan-trigger.md](notes/concept-object-info-and-replan-trigger.md) | （仅笔记；含自检清单、面试问答与来源） | — | 隐含 vs 可读出（探针）、YOLO 加相机投影与两个相同碗的歧义、VIOLA／GROOT、按预测—观测偏差触发重新预测（FFDC-WAM、AdaReP、TempoWAM，二手摘要） |
| 概念笔记：七篇文献深读，哪些在我们的机器上值得借鉴 | [concept-paper-deep-read-object-replan.md](notes/concept-paper-deep-read-object-replan.md) | （仅笔记；含面试问答与来源） | — | 池化保留位置的机制（零填充）、VIOLA 区域特征加位置编码、GROOT 的单实例假设、DINO-WM 的 patch 优于 CLS 与数据规模曲线、三种触发重新预测的做法与真实收益（主要省调用）、借鉴优先级表 |
| 概念笔记：探针怎么做、坍塌怎么办、显存估算、自己写编码器 | [concept-probe-collapse-own-encoder.md](notes/concept-probe-collapse-own-encoder.md) | （仅笔记；含自检清单与面试问答） | — | 探针四步与为什么用线性、探针 vs 解码器、坍塌的条件与四种对策、11M 参数的显存与计算量估算、经典 WM（World Models、Dreamer）的编码器、embedding 的两种含义、自己训练编码器的好处与风险 |
| 概念笔记：embedding 的几种形态、微调 ResNet18、模块能不能分开训练 | [concept-embedding-finetune-modular-training.md](notes/concept-embedding-finetune-modular-training.md) | （仅笔记；含自检清单与面试问答） | — | 向量／空间网格／token／离散编码／物体槽、NLP 的查表矩阵、微调三档与 BN／学习率／过拟合、缓存冻结部分的技巧、层不能单独训练而模块可以、World Models 与 Dreamer 的取舍；配套实验 [spatial-bc.md](../reports/spatial-bc.md)（空间头比池化好约 5%，按每一维标准化的坑） |
| 实验配套：物体位置探针、空间特征、微调 layer4（2026-11-08） | [concept-probe-collapse-own-encoder.md](notes/concept-probe-collapse-own-encoder.md)、[concept-embedding-finetune-modular-training.md](notes/concept-embedding-finetune-modular-training.md)；报告 [object-probe.md](../reports/object-probe.md)、[spatial-bc.md](../reports/spatial-bc.md)、[finetune-layer4.md](../reports/finetune-layer4.md) | [encoder_probe_basics.py](encoder_probe_basics.py)（P01–P08，含 12 道选择题） | `check_encoder_probe_basics.py` | 岭回归探针（截距不惩罚、只用训练集统计量）、平面误差、按通道标准化与“分母≈0”的坑、1×1 卷积=格子共享的线性层、训练显存估算、分层学习率的参数分组、微调为什么没赢、层与模块能不能分开训练 |
| 概念笔记：随机隐变量、GRU、RSSM、对照组在检验什么、策略算法怎么选 | [concept-stochastic-latent-gru-rssm-controls-policy.md](notes/concept-stochastic-latent-gru-rssm-controls-policy.md) | （仅笔记；含自检清单与面试问答） | — | 确定性模型预测“平均的未来”、GRU 的门、RSSM 的先验／后验／KL 与后验坍塌、F2 是无动作前瞻、五个对照组各排除哪种解释、BC／动作块／多峰头／强化学习的取舍与“对照组之间策略算法要相同” |
| 概念笔记：避免平均未来、GRU 与过期、强化学习怎么接进来、诚实前瞻、后验坍塌、KL、GRU 与 RAG | [concept-multimodal-wm-rl-kl-memory.md](notes/concept-multimodal-wm-rl-kl-memory.md) | （仅笔记；KL 的计算见 latent_basics 的 L03） | — | 随机 z／离散 token／扩散／特征空间预测的取舍、对付过期的四个办法（含“告诉策略 j”）、配合方式与训练算法是两件事、强化学习三种接法与仿真算力估算、泄漏来源、后验坍塌的原因与五种对策、KL 三条性质、压缩记忆与检索记忆 |
| 概念笔记：示教+强化学习、想象里做强化学习、记忆模块、记忆×前瞻消融、BC+MLP、动作块、多峰输出头 | [concept-rl-variants-memory-bc-chunking.md](notes/concept-rl-variants-memory-bc-chunking.md) | （仅笔记；含自检清单与面试问答） | — | 示教混进回放缓冲区／加 BC 项／优势加权、Dreamer 想象训练五步与“F2 是无动作 WM 不能直接用”、帧堆叠／GRU／Transformer／状态空间模型、2×2 消融（新增 C6）、BC 五步与复合误差、动作块与时间集成、GMM／离散化／扩散／流匹配 |
| 概念笔记：“无动作”指什么、记忆与预测、无记忆 WM 与 MPC、Transformer 与 Mamba、小扩散头、动作块与取平均、强化学习忘掉示教 | [concept-action-free-memory-mamba-rl-forgetting.md](notes/concept-action-free-memory-mamba-rl-forgetting.md) | （仅笔记；含自检清单与面试问答） | — | 过去有动作未来无动作、循环 WM 里记忆与预测是同一个转移、马尔可夫性与帧堆叠、MPC 是控制方法、现在 WM 的主流结构、Mamba 的选择性状态空间、扩散放在 WM 或策略里、动作块要配 CVAE／扩散才解决多峰、评论家冷启动等四个原因与五个对策 |
| 概念笔记：扩散怎么避免取平均、预测自己的动作算不算泄漏、多方案打分的上层、RNN→Transformer→Mamba、历史长度、CVAE、处理多峰的损失 | [concept-diffusion-intent-hierarchy-cvae-loss.md](notes/concept-diffusion-intent-hierarchy-cvae-loss.md) | （仅笔记；含自检清单与面试问答） | — | ±1 例子、泄漏看信息来源、样本内预测与交叉拟合、三层结构与难点、状态空间模型的来源、历史长度怎么选、CVAE 的 z、L1 为什么不行、赢者通吃／混合密度／扩散／能量模型 |
| 概念笔记：k／m／j／n、动作条件 WM 与预测自己的动作、MimicGen 与 SuperMimic、强化学习算法选择、路径点奖励与好奇心 | [concept-rl-algorithm-reward-shaping-mimic.md](notes/concept-rl-algorithm-reward-shaping-mimic.md) | （仅笔记；含自检清单、面试问答与来源） | — | 四个符号与 k≥m、状态动作交错序列的两种用法与泄漏规则、额外轨迹的四种来源、PPO／SAC／RLPD／Q-chunking 对示教与动作块的支持、势函数塑形的公式与四个坑、RND 与 WM 分歧、消融顺序（来源为搜索摘要，未读全文） |
| 概念笔记：WM 与策略交换信息的两条路、会不会趋同于示教、强化学习算法的取舍、路径点别人怎么做 | [concept-candidate-rollout-rl-choice-waypoints.md](notes/concept-candidate-rollout-rl-choice-waypoints.md)；实测 [action-effect.json](../reports/action-effect.json) | （仅笔记；含自检清单、面试问答与来源） | — | 路 A（只吃历史）与路 B（以策略草稿为条件、两遍推理）、路 A = 草稿来自 WM 意图的路 B、只预测动作块覆盖的 n 步、I2A 与 Seer、趋同于示教的四种情况与怎么测怎么控、单步 0.92 cm 与 16 步 12.6 cm、**动作能从上一步猜出（R² 0.91–0.98）→ WM 可能忽略动作**、PPO 在 CPU 仿真里的缺点、异策略下“存预测还是重算”、AWE 与示教势函数 |
| 概念笔记：路 B 为什么没成为主流、有没有人分析过 | [concept-why-path-b-not-mainstream.md](notes/concept-why-path-b-not-mainstream.md) | （仅笔记；含自检清单、面试问答与来源） | — | 纠正“路 B 过时”的前提、七个原因（数据、表征 vs 输入、隐式规划、模型误差、延迟、非平稳训练、van Hasselt 2019）、UVA 部署时跳过视频、Ctrl-World／VLAW／WorldVLA、仿真反事实数据是我们的独特条件 |
| 概念笔记：扰动数据、反事实测试、为什么把 WM 拆成动力学和意图 | [concept-perturbation-counterfactual-wm-split.md](notes/concept-perturbation-counterfactual-wm-split.md) | （仅笔记；含自检清单与面试问答） | — | 同历史不同动作打破捷径、分支点与保存—恢复、四种扰动、反事实测试的四个指标、动力学是物理／意图是行为、按数据来源掩码损失、把示教偏向关在意图头里 |
| 概念笔记：什么是输出头、共享主干 + 两个头的 WM 怎么训练和推理 | [concept-shared-backbone-two-heads-training.md](notes/concept-shared-backbone-two-heads-training.md) | （仅笔记；含伪代码、自检清单与面试问答） | — | 主干与头（ResNet18 的 fc、BC 的最后一层）、交错序列与因果遮罩、在 s 位置出动作在 a 位置出状态、两个损失与按位置掩码、扰动动作只作输入不作标签、教师强制、路 A／路 B 是同一个模型、与两个独立网络的比较 |
| 概念笔记：冻结一个头不等于冻结它的行为（共享主干下的表示漂移） | [concept-frozen-head-shared-backbone-drift.md](notes/concept-frozen-head-shared-backbone-drift.md) | （仅笔记；含自检清单与面试问答） | — | 更正“意图头不动先验就不变”、梯度传进主干导致漂移、灾难性遗忘、冻结主干／保留副本／复习／蒸馏／EWC、更新前后测意图误差 |
| D1 示教与仿真的对齐审计（时间对齐、初始状态、重放、确定性、仿真速度） | [d1-replay-alignment.md](notes/d1-replay-alignment.md)；报告 [replay-alignment.md](../reports/replay-alignment.md) | [alignment_basics.py](alignment_basics.py)（R01–R07，含 10 道选择题） | `check_alignment_basics.py` | 一帧 = 一个控制步（H1 1.6 cm vs H2 16.7 cm）、元数据不能替代测量、最近 ÷ 第二近的模糊度、示教起点与官方初始状态相近但不同、先 reset 再设状态才逐位确定、噪声下限、仿真每秒 12.4 步与耗时估算 |
| E1 BC 基线的闭环评估（成功率、配对比较、评估的可复现性、失败阶段） | [e1-closed-loop-eval.md](notes/e1-closed-loop-eval.md)；报告 [closed-loop-bc.md](../reports/closed-loop-bc.md) | [closed_loop_basics.py](closed_loop_basics.py)（V01–V07，含 10 道选择题） | `check_closed_loop_basics.py` | 离线损失 ≠ 闭环成功率（误差累积、DAgger 的 T²）、输入对接（旋转 180°、四元数 x,y,z,w → 轴角、夹爪二值化、落稳）、Wilson 区间、McNemar 配对检验、回合层面 vs 种子层面、LIBERO 固定物体每次 reset 随机摆放与摆放种子、GPU 渲染的像素级噪声被闭环放大（2% 回合翻转）、换摆放 22–27% 翻转（闭环 BC 很脆）、失败 2/3 是没抓起来、猜测被数据否定也照实写 |
| 概念笔记：分支点和关键点（路径点）是不是一回事；“分支点”的来历、连续动作空间下“分支”的含义 | [concept-branch-points-vs-keypoints.md](notes/concept-branch-points-vs-keypoints.md) | （仅笔记；含自检清单与面试问答） | — | 路径点是应到达的里程碑（给奖励）、分支点是试不同动作的起点（给 WM 反事实数据）、同一个关键时刻检测器两处用、分支点放在关键时刻之前、夹爪开合／物体抬起／速度为 0／AWE、D4 建议、分支是轨迹在某时刻分叉而动作仍连续（对连续空间抽样）、动作块决定分支的单位但不是分支的原因 |
| 概念笔记：分支扰动数据有没有依据、没有它会怎样（文献与我们怎么自证） | [concept-branching-evidence.md](notes/concept-branching-evidence.md) | （仅笔记；含来源、自检清单与面试问答） | — | 结论强度（明显变差而非学不会）、WorldEcho／WorldSync（仿真真值、五类示教外动作、同观测不同动作的配对监督）、DreamTrue（抓空仍预测升起）、HF-WM（夹爪变化前扰动）、Visual Foresight（随机动作数据）、观测数据识别不了动作效果、检验本身就需要分支数据、只用示教 vs 加分支的小实验 |
| 概念笔记：收集分支数据前要想清楚的问题（D4 设计） | [concept-branch-design-issues.md](notes/concept-branch-design-issues.md) | （仅笔记；含自检清单） | — | 重放漂移与前缀检查、分支长度取决于 k（扰动块 + 接着跑）、独立噪声累积只长 √n、扰动幅度与菜单、N×K 预算、从夹爪开合找关键时刻、画面来源不一致会变成捷径、划分继承、存什么、两个头的标签掩码、问题 1 的大白话、k 与分支长度、不加分支 vs 加分支 WM 怎么学（“碗正上方 3 cm”的例子）、真实后果由仿真逐步算出（先收集再训练，约 0.6 倍实时） |
| D4 扰动分支数据（关键时刻、分支点、四类扰动、前缀检查、确定性、后果统计） | [d4-branches.md](notes/d4-branches.md)；报告 [d4-branches.md](../reports/d4-branches.md) | [branching_basics.py](branching_basics.py)（K01–K07，含 10 道选择题） | `check_branching_basics.py` | reset + 重放到分支点（逐位一致 1372/1372）、夹爪开合找关键时刻、碗开头下落 7 cm 要以落稳后为基准、抬起高度相对桌面、动作值→厘米增益约 18–20 cm/16 步、独立噪声 σ√n vs 整块 σn、夹爪翻转窗口、分支继承示教划分、抓取前 68% 的点后果有分叉 |
| WM 设计总览：现状回顾、设计理念、W1–W9 逐项讲解与决定单 | 报告 [wm-design-overview.md](../reports/wm-design-overview.md) | （仅讲解） | — | token 怎么切、固定 PCA 压缩（128 维保留 95.5%）、H／k／m 与“未来 = 现在”基线、模型规模与过拟合、意图头单峰还是多峰、给定动作时动力学是确定的、损失配比、教师强制与多步训练、用扩散采样离散程度当可信度 |
| WM 第一版：训练 12 个模型、评估与几组对照（均方误差／扩散／预测变化量／只用示教／集成）、暂停续训 | [wm-v1.md](notes/wm-v1.md)；报告 [wm-v1.md](../reports/wm-v1.md) | [wm_basics.py](wm_basics.py)（G01–G10，含 19 道选择题） | `check_wm_basics.py` | 块因果注意力、交错序列下标、意图标签掩码、分支窗口、复制当前帧基线、配对辨认与成对排序、按动力学早停与“意图最好的权重”、单次采样误差 = 平均误差 + 离散、扩散从 t = 1 起步时误差放大约 300 倍与两种修法、变化量模型的损失单位、集成与同一步内的秩相关、续训要存什么与确定性核对 |

| 知识点与经验总结（全部任务，按主题） | [knowledge-summary.md](notes/knowledge-summary.md) | （汇总；题目在各套练习里） | — | 第 0 节是 WM 第一版新学的 13 条；数据与仿真、实验方法、表征、BC、WM 设计、WM 第一版结果、工程经验、研究习惯、10 道面试速答、自检清单 |

> 以后每个任务（d2-h7 起）完成后，我都会往这张表里加一行。

> 以后你在对话里问到、暴露出还不会的知识点，我会自动整理成概念笔记登记在这里，不用你再提醒。

## 怎么学（建议顺序）

1. **先读笔记**（`notes/`），重点看“实现思路”和“可能出问题的地方”。
2. **做题**：从第 1 题开始，每做完一题就运行检查器。检查器的提示会指出错在哪、往哪改。
3. **实在做不出**，先把提示再读一遍、在终端里试几行；还是不行再看参考答案。先自己做完再对照，学到的最多。
4. **对着“自检清单”过一遍**，每条都能用自己的话讲出来才算过。
5. **大声说“面试问答”**：笔记里每个问题都有口头回答模板，合上笔记自己讲一遍，卡住的地方回头看。
6. **复习**：过几天后再把自检清单和选择题过一遍；选择题是“最容易判断错的地方”。

## 统一的运行方式（在 VS Code 的 WSL 终端里）

```bash
cd ~/Job/wm-robot-lab
```

检查某个主题的全部题（没做的显示“尚未做”，不影响其他题）：

```bash
bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py
```

只检查其中几题（题号写在后面）：

```bash
bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py 2 9
```

把检查器指向参考答案（用来确认检查器本身没问题，也可以对照）：

```bash
bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py --file ~/Job/learning/exercises/baselines_basics_answers.py
```

把上面的 `check_baselines_basics.py` 换成 `check_torch_basics.py`（d2-h5）、`check_data_audit_basics.py`（d2-h2）或 `check_splits_basics.py`（d2-h4），就是对应那一套；每一套都有 `--file ..._answers.py` 的用法。

## 这些材料可信到什么程度

- **检查器已被验证**：参考答案全部通过；题目原样全部显示“尚未做”；另外人为造了大批典型错误版本，检查器基本都能抓住（d2-h5：34 个全抓住；d2-h6：29 个中抓住 28 个，漏掉的 1 个在数学上与正确版本等价，笔记里有解释；d2-h2：12 个中抓住 11 个，漏掉的 1 个——“水平相关配错了一行”——在我造的测试数据上不改变结果，属于测试数据的区分力局限；d2-h4：12 个全抓住；d3-h2：25 个全抓住；d3-h3：19 个全抓住；d3-h4：18 个中抓住 17 个，漏掉的 1 个在数学上等价——NaN 比较本来就恒为假；概念题：15 个全抓住）。
- **d2-h2、d2-h4 的材料是回头补写的**：当时的工作已经做完，这次补的是知识点说明和练习；其中 d2-h4 的几个检查项会读取项目里真实冻结的 `splits.json`、`train_stats.json` 去复现。
- **没验证的**：题目的难度顺序只是我的估计，还没有人实际做过一遍；如果你觉得某题太难或说明不清，告诉我，我来改。
- **笔记里的数字**都是本机实测；标“推断”的是我的解释，没有验证。
- 这些代码是我写的，不是你亲手写的；材料的目的是让你能理解、复述、改写它们。
