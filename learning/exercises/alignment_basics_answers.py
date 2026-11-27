"""alignment_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。"""
import numpy as np


def r01_traj_error_cm(sim_pos, demo_pos):
    """参考实现：sim_pos 形状 (n1, 3)，demo_pos 形状 (n2, 3)，单位米。只比较共同长度 n = min(n1, n2) 的前 n 步，
    返回形状 (n,) 的数组：每一步的欧氏距离，单位厘米。
    例子：sim=[[0,0,0],[0.03,0.04,0]]，demo=[[0,0,0.01],[0,0,0],[1,1,1]] → [1.0, 5.0]
    陷阱：长度不同时直接相减会报错；忘了乘 100；对整段求一个范数而不是每步一个。"""
    n = min(len(sim_pos), len(demo_pos))                                        # 只比较共同长度
    return np.linalg.norm(np.asarray(sim_pos, float)[:n] - np.asarray(demo_pos, float)[:n], axis=1) * 100   # 每步一个距离，米 → 厘米


def r02_expand_actions(actions, repeat):
    """参考实现：actions 形状 (L, 7)。返回每个动作**连续**执行 repeat 次后的序列，形状 (L*repeat, 7)。
    repeat=2 时顺序是 a0, a0, a1, a1, …（这就是假设 H2：一帧 = 两个控制步）。
    陷阱：np.tile 得到的是 a0, a1, …, a0, a1, …（整段重复），不对；要逐个重复（np.repeat，沿第 0 维）。"""
    return np.repeat(np.asarray(actions), repeat, axis=0)                     # 逐个重复：a0,a0,a1,a1,…（不是 np.tile）


def r03_frames_from_sim(sim_states, repeat, n_frames):
    """参考实现：sim_states 形状 (T+1, d)：仿真第 0 步（初始）到执行了 T 步之后的状态。动作按 repeat 展开执行，
    所以数据集第 t 帧对应“仿真执行了 t*repeat 步之后”的状态。返回形状 (n, d)：数据集第 0、1、…、n−1 帧对应的仿真状态，
    n = min(n_frames, 能取到的帧数)。
    例子：repeat=2，sim_states 有 7 行（第 0..6 步）→ 可取第 0、2、4、6 行；n_frames=3 → 取第 0、2、4 行。"""
    return np.asarray(sim_states)[::repeat][:n_frames]                         # 第 t 帧 = 执行了 t*repeat 步之后


def r04_nearest_with_ratio(dists):
    """参考实现：dists 形状 (K,)，K ≥ 2：一个查询到 K 个候选的距离。返回一个元组
        (最近的下标 int, 最近距离 float, 第二近距离 float, 最近 ÷ 第二近 float)
    比值接近 1 说明最近的和第二近的差不多，匹配不可靠（D1 用画面特征匹配时约 0.98）。
    例子：[3.0, 1.0, 2.0] → (1, 1.0, 2.0, 0.5)
    陷阱：先 sort 再找下标会丢掉原来的下标——用 argsort；返回 numpy 类型而不是 Python 的 int／float。"""
    d = np.asarray(dists, float)
    o = np.argsort(d)                                                           # argsort 保留原下标
    return int(o[0]), float(d[o[0]]), float(d[o[1]]), float(d[o[0]] / d[o[1]])


def r05_max_pairwise_gap_cm(runs):
    """参考实现：runs 是若干次重放的末端轨迹组成的列表，每个形状 (T_i, 3)，单位米，长度可能不同。
    对**所有两两组合**，在它俩的共同长度上算逐元素绝对差的最大值；返回所有组合里最大的那个，单位厘米（Python float）。
    只有一次重放时返回 0.0。
    例子：[[[0,0,0],[0,0,0]], [[0,0,0],[0,0.01,0],[9,9,9]]] → 1.0（第三行不在共同长度里）
    陷阱：只比较相邻两次；没截到共同长度；忘了乘 100。"""
    best = 0.0
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):                                       # 所有两两组合，不只是相邻
            n = min(len(runs[i]), len(runs[j]))
            best = max(best, float(np.abs(np.asarray(runs[i], float)[:n] - np.asarray(runs[j], float)[:n]).max()))
    return best * 100


def r06_branch_hours(n_branches, prefix_steps, chunk_steps, steps_per_sec):
    """参考实现：为了确定性，每条分支都要：reset → 设初始状态 → 重放 prefix_steps 步到分支点 → 执行 chunk_steps 步。
    返回收集 n_branches 条分支的总耗时，单位小时（Python float）。忽略 reset 本身的耗时。
    例子：500 条、前缀 50 步、块 16 步、每秒 12.4 步 → 500 × 66 ÷ 12.4 ÷ 3600 ≈ 0.739
    steps_per_sec ≤ 0 时抛出 ValueError。
    陷阱：忘了前缀（只算块的步数）；秒和小时换算错。"""
    if steps_per_sec <= 0:
        raise ValueError("steps_per_sec 必须大于 0")
    return float(n_branches * (prefix_steps + chunk_steps) / steps_per_sec / 3600)   # 前缀也要算


QUIZ_ALIGN = {"q1": "C", "q2": "A", "q3": "D", "q4": "B", "q5": "A", "q6": "C", "q7": "D", "q8": "B", "q9": "A", "q10": "C"}
