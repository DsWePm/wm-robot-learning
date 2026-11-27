"""branching_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。"""
import math

import numpy as np


def k01_gripper_keypoints(actions):
    """参考实现：actions：(L, 7) 示教动作，第 7 维（下标 6）是夹爪命令，> 0 表示闭合，≤ 0 表示张开。
    返回 (grasp, release)，都是 Python int 或 None：
      grasp   = 第一次“闭合”的那一步下标：从张开变成闭合的那一步；如果第 0 步就是闭合，grasp = 0；从没闭合过 → None
      release = grasp 之后，最后一次从闭合变成张开的那一步下标；没有 → None
    例子：夹爪命令 [-1, -1, 1, 1, -1] → (2, 4)；[-1, 1, -1, 1, 1, -1, -1] → (1, 5)（有的示教反复抓，取第一次抓、最后一次放）。
    陷阱：下标差一（np.diff 的结果比原数组短 1）；取了第一次松开而不是最后一次；没处理“一开始就闭合”。"""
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
    """参考实现：想让末端在一个 16 步的动作块内沿 direction 方向偏 offset_cm 厘米。
    实测：恒定动作 1.0 连续 16 步，末端沿 x、y、z 分别移动 gain_cm_per_unit 厘米（近似线性）。
    返回长度 3 的数组：每步要加在位置 3 维上的恒定偏置（动作单位）= offset_cm × 单位方向 / gain（逐维相除）。
    例子：offset_cm=1.78、direction=(1,0,0) → [0.1, 0, 0]。
    陷阱：direction 没有先归一化（例如 (3,4,0) 要变成 (0.6,0.8,0)）；乘了 gain 而不是除以 gain。"""
    v = np.asarray(direction, dtype=float)
    v = v / np.linalg.norm(v)                                        # 先归一化
    return offset_cm * v / np.asarray(gain_cm_per_unit, dtype=float)  # 厘米 ÷ (厘米/动作单位) = 动作单位


def k03_flip_window(chunk, start, length):
    """参考实现：chunk：(n, 7) 动作块。把第 start .. start+length-1 步的夹爪命令（下标 6）取反，返回新数组；
    其他维度、窗口外的步都不变；**不能修改传进来的 chunk**。
    陷阱：直接在原数组上改（调用者手里的基础块被悄悄改掉，后面的分支都会受影响）；把整行都取反。"""
    out = np.array(chunk, dtype=float, copy=True)                    # 复制，不改调用者的数组
    out[start:start + length, 6] = -out[start:start + length, 6]
    return out


def k04_cumulative_std(sigma, n, correlated):
    """参考实现：每一步给位置加一个噪声，n 步之后累积位移的标准差是多少？
      correlated=False：每步独立、标准差 sigma → 累积标准差 sigma·√n
      correlated=True ：整块用同一个值（标准差 sigma）→ 累积标准差 sigma·n
    返回 Python float。例子：sigma=0.1、n=16 → 独立 0.4，整块 1.6。
    这就是为什么“每步独立加噪声”只让轨迹抖一抖，产生不了“另一种做法”。"""
    return float(sigma * n) if correlated else float(sigma * math.sqrt(n))   # 独立：方差相加 n·σ²；整块：位移 = n·b


def k05_prefix_ok(kind, t, bowl, eef, success, rest=5):
    """参考实现：判断分支点 t 的前缀是否合理，返回 Python bool。
    bowl、eef：(T, 3) 碗和末端的位置轨迹（米）；success：(T,) 布尔；rest：碗落稳后的下标。
      任何类型：success[t] 为真 → 不合理（任务已经完成，没有分支的意义）
      kind == "grasp"  ：碗相对 bowl[rest] 的移动（三维距离）< 0.01 米
      kind == "release"：碗比 bowl[rest] 高 0.02 米以上，且碗与末端的距离 < 0.08 米
      其他 kind        ：合理
    陷阱：用 bowl[0] 当基准——官方初始状态里碗悬在空中，开头 3 步会下落约 7 cm（实测），用 bowl[0] 会把所有抓取前的分支点都判成“碗被碰过”。"""
    bowl, eef = np.asarray(bowl, dtype=float), np.asarray(eef, dtype=float)
    if success[t]:
        return False
    if kind == "grasp":
        return bool(np.linalg.norm(bowl[t] - bowl[rest]) < 0.01)     # 基准取落稳后的 bowl[rest]
    if kind == "release":
        return bool(bowl[t, 2] - bowl[rest, 2] > 0.02 and np.linalg.norm(bowl[t] - eef[t]) < 0.08)
    return True


def k06_lift_outcome(bowl_z, z_rest, lift_thr=0.03):
    """参考实现：bowl_z：(T,) 一条分支里碗的高度（米）；z_rest：碗落稳后放在桌上的高度。
    返回 (max_lift_cm, lifted)：max_lift_cm = max(bowl_z − z_rest) × 100（Python float），lifted = 最大抬起 ≥ lift_thr（Python bool）。
    陷阱：用 bowl_z[0]（分支第一帧）当基准——松开前的分支点上碗已经被抬着，抬起高度会被算成 0。"""
    m = float(np.max(np.asarray(bowl_z, dtype=float) - z_rest))      # 相对桌面上的高度，不是相对分支第一帧
    return m * 100, bool(m >= lift_thr)


QUIZ_BRANCH = {"q1": "B", "q2": "C", "q3": "A", "q4": "D", "q5": "B", "q6": "C", "q7": "D", "q8": "A", "q9": "B", "q10": "C"}
