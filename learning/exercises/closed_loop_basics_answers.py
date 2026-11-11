"""closed_loop_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。"""
import math

import numpy as np


def v01_quat_to_axisangle(q):
    q = np.asarray(q, dtype=float).copy()
    w = min(1.0, max(-1.0, q[3]))                               # robosuite：w 在最后；截断防止 acos 越界
    den = math.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3)                                       # 没有旋转（或数值上分不出轴）
    return q[:3] * 2.0 * math.acos(w) / den


def v02_binarize_gripper(g):
    return np.where(np.asarray(g, dtype=float) > 0, 1.0, -1.0)  # 0 也算张开；np.sign 会给出 0


def v03_wilson_interval(k, n, z=1.96):
    if n <= 0:
        raise ValueError("n 必须大于 0")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(p), float(center - half), float(center + half)


def v04_mean_std_over_seeds(rates):
    r = np.asarray(rates, dtype=float)
    return float(r.mean()), float(r.std())                     # ddof=0，与评估脚本一致


def v05_median_steps_success(steps, success):
    s = [st for st, ok in zip(steps, success) if ok]           # 只看成功的回合
    return float(np.median(s)) if s else None


def v06_mcnemar_p(a_success, b_success):
    a, b_ = np.asarray(a_success).astype(bool), np.asarray(b_success).astype(bool)
    b = int((a & ~b_).sum())                                     # A 成功、B 失败
    c = int((~a & b_).sum())                                     # A 失败、B 成功
    m = b + c
    if m == 0:
        return b, c, 1.0
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1)) * 0.5 ** m
    return b, c, float(min(1.0, 2 * tail))                       # 双侧


QUIZ_CLOSED_LOOP = {"q1": "C", "q2": "A", "q3": "B", "q4": "D", "q5": "A", "q6": "B", "q7": "C", "q8": "D", "q9": "B", "q10": "B"}
