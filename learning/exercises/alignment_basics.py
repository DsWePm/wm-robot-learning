"""配套练习：D1 示教与仿真的对齐审计（重放、时间对齐、初始状态匹配、确定性、耗时估算）——6 道代码小题 + 1 组选择题。

先读：
  notes/d1-replay-alignment.md
  ../reports/replay-alignment.md

怎么做
  1. 从 R01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。只用 numpy。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_alignment_basics.py        # 检查全部
         bash scripts/run.sh python ~/Job/learning/exercises/check_alignment_basics.py 2 4    # 只检查 R02、R04
  3. 实在做不出，先把提示再读一遍；还是不行再看 alignment_basics_answers.py。

这些题分别在练什么
  R01  轨迹误差（厘米）
  R02  按时间对齐假设展开动作（H1／H2）
  R03  把仿真轨迹按帧对齐到示教
  R04  最近邻匹配与“模糊度”
  R05  多次重放的最大差（确定性）
  R06  分支数据的耗时估算
  R07  10 道选择题
"""
import numpy as np


def r01_traj_error_cm(sim_pos, demo_pos):
    """【R01 轨迹误差】sim_pos 形状 (n1, 3)，demo_pos 形状 (n2, 3)，单位米。只比较共同长度 n = min(n1, n2) 的前 n 步，
    返回形状 (n,) 的数组：每一步的欧氏距离，单位厘米。
    例子：sim=[[0,0,0],[0.03,0.04,0]]，demo=[[0,0,0.01],[0,0,0],[1,1,1]] → [1.0, 5.0]
    陷阱：长度不同时直接相减会报错；忘了乘 100；对整段求一个范数而不是每步一个。
    """
    raise NotImplementedError


def r02_expand_actions(actions, repeat):
    """【R02 展开动作】actions 形状 (L, 7)。返回每个动作**连续**执行 repeat 次后的序列，形状 (L*repeat, 7)。
    repeat=2 时顺序是 a0, a0, a1, a1, …（这就是假设 H2：一帧 = 两个控制步）。
    陷阱：np.tile 得到的是 a0, a1, …, a0, a1, …（整段重复），不对；要逐个重复（np.repeat，沿第 0 维）。
    """
    raise NotImplementedError


def r03_frames_from_sim(sim_states, repeat, n_frames):
    """【R03 按帧对齐】sim_states 形状 (T+1, d)：仿真第 0 步（初始）到执行了 T 步之后的状态。动作按 repeat 展开执行，
    所以数据集第 t 帧对应“仿真执行了 t*repeat 步之后”的状态。返回形状 (n, d)：数据集第 0、1、…、n−1 帧对应的仿真状态，
    n = min(n_frames, 能取到的帧数)。
    例子：repeat=2，sim_states 有 7 行（第 0..6 步）→ 可取第 0、2、4、6 行；n_frames=3 → 取第 0、2、4 行。
    """
    raise NotImplementedError


def r04_nearest_with_ratio(dists):
    """【R04 最近邻与模糊度】dists 形状 (K,)，K ≥ 2：一个查询到 K 个候选的距离。返回一个元组
        (最近的下标 int, 最近距离 float, 第二近距离 float, 最近 ÷ 第二近 float)
    比值接近 1 说明最近的和第二近的差不多，匹配不可靠（D1 用画面特征匹配时约 0.98）。
    例子：[3.0, 1.0, 2.0] → (1, 1.0, 2.0, 0.5)
    陷阱：先 sort 再找下标会丢掉原来的下标——用 argsort；返回 numpy 类型而不是 Python 的 int／float。
    """
    raise NotImplementedError


def r05_max_pairwise_gap_cm(runs):
    """【R05 确定性】runs 是若干次重放的末端轨迹组成的列表，每个形状 (T_i, 3)，单位米，长度可能不同。
    对**所有两两组合**，在它俩的共同长度上算逐元素绝对差的最大值；返回所有组合里最大的那个，单位厘米（Python float）。
    只有一次重放时返回 0.0。
    例子：[[[0,0,0],[0,0,0]], [[0,0,0],[0,0.01,0],[9,9,9]]] → 1.0（第三行不在共同长度里）
    陷阱：只比较相邻两次；没截到共同长度；忘了乘 100。
    """
    raise NotImplementedError


def r06_branch_hours(n_branches, prefix_steps, chunk_steps, steps_per_sec):
    """【R06 耗时估算】为了确定性，每条分支都要：reset → 设初始状态 → 重放 prefix_steps 步到分支点 → 执行 chunk_steps 步。
    返回收集 n_branches 条分支的总耗时，单位小时（Python float）。忽略 reset 本身的耗时。
    例子：500 条、前缀 50 步、块 16 步、每秒 12.4 步 → 500 × 66 ÷ 12.4 ÷ 3600 ≈ 0.739
    steps_per_sec ≤ 0 时抛出 ValueError。
    陷阱：忘了前缀（只算块的步数）；秒和小时换算错。
    """
    raise NotImplementedError


# 【R07 选择题】把每题的答案字母（"A"/"B"/"C"/"D"）填进 QUIZ_ALIGN。
#
# q1 数据集元数据写 10 fps，仿真控制 20 Hz。D1 实测的结论是？
#    A 一帧 = 两个控制步      B 无法判断
#    C 一帧 = 一个控制步（H1 误差 1.6 cm，H2 16.7 cm）      D 需要在帧之间插值
# q2 这件事给的教训是？
#    A 元数据的标签不能替代测量；关键假设要用可检验的指标（例如重放误差）来判断
#    B 元数据总是对的      C 以后都应该用 H2      D 这和 WM 没有关系
# q3 用画面特征匹配官方初始状态，“最近 ÷ 第二近”约 0.98，说明？
#    A 匹配非常可靠      B 所有示教都从同一个初始状态出发      C 编码器坏了
#    D 最近的和第二近的差不多近，匹配不可靠（官方初始状态的画面彼此很像）
# q4 按机械臂起始位置匹配，最近距离中位数约 0.5 cm（而不是接近 0），说明？
#    A 示教精确地从官方初始状态出发      B 示教的起点与官方初始状态相近但不相同（推断）
#    C 仿真坏了      D 末端位置的单位弄错了
# q5 改用起始位置匹配后，20 条示教的开环重放成功率从 55% 升到 80%。说明？
#    A 起点越接近，开环重放越能复现示教      B 画面特征比起始位置更可靠
#    C 重放结果与起点无关      D 示教本身大多是失败的
# q6 同一条示教重放 3 次：只调用 set_init_state 时最大差 0.1–0.56 cm；先 env.reset() 再 set_init_state 时为 0。对扰动数据的含义？
#    A 无所谓      B 应该再多加一些噪声
#    C 每条分支前都要先 reset，否则“换动作带来的变化”里会混进仿真自身的变化      D 必须换一个仿真器
# q7 为什么分支时采用“reset + 重放前缀”，而不是在分支点直接保存—恢复物理状态？
#    A 保存—恢复一定更慢      B MuJoCo 不能保存状态      C 前缀越长数据越好
#    D 目前只验证了“reset 后从头执行”是逐位确定的；只恢复物理状态时，其他内部状态可能不同，确定性没保证
# q8 仿真每秒约 12.4 个控制步（含 256×256 渲染）。单个环境跑 100 万步强化学习大约要多久？
#    A 约 2 小时      B 约 22 小时      C 约 1 周      D 约 10 分钟
# q9 开环重放示教动作只有一半到八成能成功，最可能的原因是？
#    A 起点（机械臂和物体）与示教不完全相同，接触阶段对小偏差敏感，开环又没有反馈去修正
#    B 动作文件损坏      C 仿真速度太慢      D 夹爪的方向反了
# q10 这些重放出来的任务中途状态，能不能当扰动数据的分支点？
#    A 不能，分支点必须精确复现示教      B 只能用最终成功的那些
#    C 能：分支点只需是合理的任务中途状态（D3 的决定），关键是分支本身要确定      D 只能用失败的那些
QUIZ_ALIGN = {f"q{i}": None for i in range(1, 11)}
