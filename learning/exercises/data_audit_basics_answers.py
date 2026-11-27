"""data_audit_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_data_audit_basics.py --file ~/Job/learning/exercises/data_audit_basics_answers.py
"""
import numpy as np
import pandas as pd


def a01_stack_cells(column):
    """参考实现：column 是 pandas 的 Series，每个格子是一个形状 (D,) 的 numpy 数组（float32）。
    返回形状 (N, D)、类型 float64 的二维数组（N 是行数）。"""
    return np.stack(column.to_numpy()).astype(np.float64)                          # (N,) 的对象数组 → (N, D) 的真矩阵


def a02_timestamps_ok(ts, fps, atol=1e-4):
    """参考实现：ts 是一维时间戳数组（可能是 float32）。返回 True 当且仅当：
    ① 第一个时间戳约等于 0（误差不超过 atol）；② 相邻时间戳的间隔都约等于 1/fps（误差不超过 atol）。只有一个元素时只检查①。"""
    ts = np.asarray(ts)
    if abs(float(ts[0])) > atol:                                                   # ① 从 0 开始
        return False
    return bool(np.allclose(np.diff(ts), 1 / fps, atol=atol, rtol=0))              # ② 间隔恒定（带容差；只有一个元素时 diff 为空，返回 True）


def a03_finite_in_range(a, lo, hi):
    """参考实现：a 是任意形状的浮点数组。返回 True 当且仅当：没有 NaN、没有 ±inf，并且所有数都在 [lo, hi] 之内（含两端）。"""
    a = np.asarray(a)
    return bool(np.isfinite(a).all() and a.min() >= lo and a.max() <= hi)          # 先查有限性，再比较范围（NaN 比较永远为假）


def a04_gripper_summary(grip):
    """参考实现：grip 是一维数组（夹爪动作）。返回字典：
        {"counts": {取值(float): 出现次数(int), ...},     # 例如 {-1.0: 45, 1.0: 39}
         "flips": 相邻两帧取值不同的次数(int),
         "only_pm1": 取值是否只有 -1 和 +1(bool)}
    例子：[-1,-1,1,1,1,-1] → counts {-1.0: 3, 1.0: 3}，flips 2，only_pm1 True。（一次抓取、一次释放 = 翻转 2 次）
    背景：夹爪是开关量，要和连续动作分开统计；翻转次数能一眼看出这条示教里抓/放了几次。
    提示：np.unique(grip, return_counts=True)；(np.diff(grip) != 0).sum()。"""
    grip = np.asarray(grip)
    vals, cnt = np.unique(grip, return_counts=True)
    return {"counts": {float(v): int(c) for v, c in zip(vals, cnt)},
            "flips": int((np.diff(grip) != 0).sum()),
            "only_pm1": bool(set(vals.tolist()) <= {-1.0, 1.0})}


def a05_diag_corr(a, b):
    """参考实现：a、b 形状都是 (N, D)。返回形状 (D,) 的数组：第 i 个数 = a 的第 i 列与 b 的第 i 列的皮尔逊相关系数。"""
    return np.array([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(a.shape[1])])   # 第 i 列对第 i 列


def a06_lagged_pairs(a, d, k):
    """参考实现：a 形状 (L, D)：L 帧的动作；d 形状 (L-1, D)：L-1 个状态变化，d[j] = s_{j+1} - s_j。
    返回 (a_sel, d_sel)：把 a[t] 与 d[t+k] 配成一对，t 取遍所有"t 和 t+k 都没有越界"的值（0 <= t < L 且 0 <= t+k < L-1），按 t 从小到大。
    k 可以是负数。没有合法配对时返回两个形状 (0, D) 的数组。"""
    ts = [t for t in range(len(a)) if 0 <= t + k < len(d)]                         # 显式检查下标范围，避免负下标绕回末尾
    if not ts:
        return np.zeros((0, a.shape[1])), np.zeros((0, d.shape[1]))
    return a[ts], d[[t + k for t in ts]]


def a07_looks_like_delta(action, state):
    """参考实现：action、state 形状都是 (N, 3)（动作前 3 维、末端位置）。
    只用前 N-1 行的动作 action[:-1]，比较两种逐维相关的绝对值平均：
        c_delta = 动作与"位置变化 state[1:] - state[:-1]"的逐维相关
        c_level = 动作与"位置本身 state[:-1]"的逐维相关
    返回 Python bool：c_delta 的绝对值平均 > c_level 的绝对值平均，则认为是"增量控制"（True），否则是"绝对位置控制"（False）。
    请调用你自己的 a05_diag_corr。"""
    a, s = np.asarray(action)[:-1], np.asarray(state)
    c_delta = a05_diag_corr(a, s[1:] - s[:-1])
    c_level = a05_diag_corr(a, s[:-1])
    return bool(np.abs(c_delta).mean() > np.abs(c_level).mean())


QUIZ_AUDIT = {"q1": "C", "q2": "B", "q3": "D", "q4": "A", "q5": "B", "q6": "C", "q7": "D", "q8": "C"}
