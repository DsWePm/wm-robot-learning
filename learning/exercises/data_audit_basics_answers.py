"""data_audit_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_data_audit_basics.py --file ~/Job/learning/exercises/data_audit_basics_answers.py
"""
import numpy as np
import pandas as pd


def a01_stack_cells(column):
    return np.stack(column.to_numpy()).astype(np.float64)                          # (N,) 的对象数组 → (N, D) 的真矩阵


def a02_timestamps_ok(ts, fps, atol=1e-4):
    ts = np.asarray(ts)
    if abs(float(ts[0])) > atol:                                                   # ① 从 0 开始
        return False
    return bool(np.allclose(np.diff(ts), 1 / fps, atol=atol, rtol=0))              # ② 间隔恒定（带容差；只有一个元素时 diff 为空，返回 True）


def a03_finite_in_range(a, lo, hi):
    a = np.asarray(a)
    return bool(np.isfinite(a).all() and a.min() >= lo and a.max() <= hi)          # 先查有限性，再比较范围（NaN 比较永远为假）


def a04_gripper_summary(grip):
    grip = np.asarray(grip)
    vals, cnt = np.unique(grip, return_counts=True)
    return {"counts": {float(v): int(c) for v, c in zip(vals, cnt)},
            "flips": int((np.diff(grip) != 0).sum()),
            "only_pm1": bool(set(vals.tolist()) <= {-1.0, 1.0})}


def a05_diag_corr(a, b):
    return np.array([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(a.shape[1])])   # 第 i 列对第 i 列


def a06_lagged_pairs(a, d, k):
    ts = [t for t in range(len(a)) if 0 <= t + k < len(d)]                         # 显式检查下标范围，避免负下标绕回末尾
    if not ts:
        return np.zeros((0, a.shape[1])), np.zeros((0, d.shape[1]))
    return a[ts], d[[t + k for t in ts]]


def a07_looks_like_delta(action, state):
    a, s = np.asarray(action)[:-1], np.asarray(state)
    c_delta = a05_diag_corr(a, s[1:] - s[:-1])
    c_level = a05_diag_corr(a, s[:-1])
    return bool(np.abs(c_delta).mean() > np.abs(c_level).mean())


QUIZ_AUDIT = {"q1": "C", "q2": "B", "q3": "D", "q4": "A", "q5": "B", "q6": "C", "q7": "D", "q8": "C"}
