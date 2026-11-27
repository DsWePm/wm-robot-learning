# 本轮删除与保留

[返回代码导览](overview.md)

本轮在 Ubuntu-24.04 的 /home/denni/Job 整理。操作前保存了目录外备份，包含当时未提交的代码；没有清理权重、数据、录像或历史报告。

## 删除的代码

| 文件 | 原用途 | 删除依据 | 替代入口 |
| --- | --- | --- | --- |
| learning/scripts/d2_teaching_demo.py | 一次性串讲示教读取、对齐、划分、归一化和编码。 | 只有历史日志提及，无代码导入；相关能力已由独立工具和配套练习覆盖。 | data_windows.py、encode_features.py、audit_episode.py、check_splits.py、check_features.py 和 exercises。 |
| learning/archive/route-a/route_a_keyframes.py | 已废弃路线 A 的旧关键帧损失加权。 | 当前代码没有导入，当前联合生成采用 route_one_subgoals.py 和 joint_data.py。 | 当前目标标签与联合监督模块。 |

备份位置：/home/denni/job-maintenance-backups/20261125-140305。历史日志里的原命令作为当时记录保留，需要重现已删除脚本本身时可从备份取回。

## 保留的探测脚本

- **gl_probe.py** 用最小 MuJoCo 场景检查实际 OpenGL 渲染器。如果 LIBERO 尚未启动就报图形错误，它能单独检查渲染后端。
- **bench_render.py** 在真实 LIBERO 场景测每个控制步与双相机渲染的耗时，仍可用于排查仿真变慢。
- **compare_render.py** 比较 CPU、GPU 与示教画面，仍可检查相机方向和视觉输入差异。
- **audit_replay_alignment.py** 核对动作、帧和状态对齐，仍影响数据可信度。
- **probe_object_position.py** 检查视觉特征能否读出碗位置，使用真值作诊断标签；真值不直接输入当前策略。
- 其他探测文件在[探测与数据检查](diagnostics.md)逐个说明。

## 有历史主程序但当前仍被复用的文件

- **collect_branches.py** 的 Recorder 和 step 负责当前评估记录。
- **run_grasp_policy_pilot.py** 的 Observer 负责当前相机特征编码。
- **eval_wm.py** 的 probe_z 负责当前相机位置读出。

删除这些文件会破坏当前评估的导入。它们的历史主程序仍保留用于报告复现，当前并未重新运行这些实验。

## 练习为何保留

exercises 的题目、检查器和参考答案是独立学习资产，不是正式训练依赖。保留题意与检查提示，删除的是正式编码器中的“你来写”“由我写好”等旧协作标记和重复基础操作提示。没有代写未完成练习。

## 整理方式

为文件补中文用途，为 Python 函数与前端命名函数补中文说明。保留解释时间对齐、掩码、标准化和真值用途的实现注释。Python 整理通过去除文档字符串后的语法树比较，核对执行逻辑一致；网站新增代码导航另做页面和链接验证。损失公式、训练配方、采样规则及评估成功条件没有因整理改动。
