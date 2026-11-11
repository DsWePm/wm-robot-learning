"""alignment_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。"""
import numpy as np


def r01_traj_error_cm(sim_pos, demo_pos):
    n = min(len(sim_pos), len(demo_pos))                                        # 只比较共同长度
    return np.linalg.norm(np.asarray(sim_pos, float)[:n] - np.asarray(demo_pos, float)[:n], axis=1) * 100   # 每步一个距离，米 → 厘米


def r02_expand_actions(actions, repeat):
    return np.repeat(np.asarray(actions), repeat, axis=0)                     # 逐个重复：a0,a0,a1,a1,…（不是 np.tile）


def r03_frames_from_sim(sim_states, repeat, n_frames):
    return np.asarray(sim_states)[::repeat][:n_frames]                         # 第 t 帧 = 执行了 t*repeat 步之后


def r04_nearest_with_ratio(dists):
    d = np.asarray(dists, float)
    o = np.argsort(d)                                                           # argsort 保留原下标
    return int(o[0]), float(d[o[0]]), float(d[o[1]]), float(d[o[0]] / d[o[1]])


def r05_max_pairwise_gap_cm(runs):
    best = 0.0
    for i in range(len(runs)):
        for j in range(i + 1, len(runs)):                                       # 所有两两组合，不只是相邻
            n = min(len(runs[i]), len(runs[j]))
            best = max(best, float(np.abs(np.asarray(runs[i], float)[:n] - np.asarray(runs[j], float)[:n]).max()))
    return best * 100


def r06_branch_hours(n_branches, prefix_steps, chunk_steps, steps_per_sec):
    if steps_per_sec <= 0:
        raise ValueError("steps_per_sec 必须大于 0")
    return float(n_branches * (prefix_steps + chunk_steps) / steps_per_sec / 3600)   # 前缀也要算


QUIZ_ALIGN = {"q1": "C", "q2": "A", "q3": "D", "q4": "B", "q5": "A", "q6": "C", "q7": "D", "q8": "B", "q9": "A", "q10": "C"}
