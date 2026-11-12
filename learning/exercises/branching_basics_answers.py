"""branching_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。"""
import math

import numpy as np


def k01_gripper_keypoints(actions):
    closed = np.asarray(actions, dtype=float)[:, 6] > 0
    up = np.where(~closed[:-1] & closed[1:])[0] + 1                 # np.diff 少一位，所以 +1 得到“变成闭合的那一步”
    if closed[0]:
        up = np.r_[0, up]                                            # 一开始就闭合
    if len(up) == 0:
        return None, None
    grasp = int(up[0])
    down = np.where(closed[:-1] & ~closed[1:])[0] + 1
    down = down[down > grasp]
    return grasp, (int(down[-1]) if len(down) else None)             # 最后一次松开


def k02_translate_bias(offset_cm, direction, gain_cm_per_unit=(17.8, 19.7, 19.4)):
    v = np.asarray(direction, dtype=float)
    v = v / np.linalg.norm(v)                                        # 先归一化
    return offset_cm * v / np.asarray(gain_cm_per_unit, dtype=float)  # 厘米 ÷ (厘米/动作单位) = 动作单位


def k03_flip_window(chunk, start, length):
    out = np.array(chunk, dtype=float, copy=True)                    # 复制，不改调用者的数组
    out[start:start + length, 6] = -out[start:start + length, 6]
    return out


def k04_cumulative_std(sigma, n, correlated):
    return float(sigma * n) if correlated else float(sigma * math.sqrt(n))   # 独立：方差相加 n·σ²；整块：位移 = n·b


def k05_prefix_ok(kind, t, bowl, eef, success, rest=5):
    bowl, eef = np.asarray(bowl, dtype=float), np.asarray(eef, dtype=float)
    if success[t]:
        return False
    if kind == "grasp":
        return bool(np.linalg.norm(bowl[t] - bowl[rest]) < 0.01)     # 基准取落稳后的 bowl[rest]
    if kind == "release":
        return bool(bowl[t, 2] - bowl[rest, 2] > 0.02 and np.linalg.norm(bowl[t] - eef[t]) < 0.08)
    return True


def k06_lift_outcome(bowl_z, z_rest, lift_thr=0.03):
    m = float(np.max(np.asarray(bowl_z, dtype=float) - z_rest))      # 相对桌面上的高度，不是相对分支第一帧
    return m * 100, bool(m >= lift_thr)


QUIZ_BRANCH = {"q1": "B", "q2": "C", "q3": "A", "q4": "D", "q5": "B", "q6": "C", "q7": "D", "q8": "A", "q9": "B", "q10": "C"}
