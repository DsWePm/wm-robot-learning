"""closed_loop_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。"""
import math

import numpy as np


def v01_quat_to_axisangle(q):
    """参考实现：q 是长度 4 的四元数，**robosuite 的顺序是 (x, y, z, w)**（w 在最后）。返回长度 3 的轴角向量：
        先把 w 截到 [-1, 1]；den = sqrt(1 - w²)；若 den 接近 0（用 math.isclose(den, 0.0)）返回 [0, 0, 0]；
        否则返回 (x, y, z) × 2·acos(w) / den。
    这就是 robosuite.utils.transform_utils.quat2axisangle 的做法，也是数据集 observation.state 第 4–6 维的来源（E1 已核对）。
    注意：w < 0 时角度 2·acos(w) 会大于 π——数据集里第 4 维的值就跨过了 π（例如 3.13 到 3.29）。
    陷阱：把 w 当成第 0 个元素；没截断 w（数值误差让 |w| 略大于 1 时 acos 报错）；den 为 0 时除零。"""
    q = np.asarray(q, dtype=float).copy()
    w = min(1.0, max(-1.0, q[3]))                               # robosuite：w 在最后；截断防止 acos 越界
    den = math.sqrt(1.0 - w * w)
    if math.isclose(den, 0.0):
        return np.zeros(3)                                       # 没有旋转（或数值上分不出轴）
    return q[:3] * 2.0 * math.acos(w) / den


def v02_binarize_gripper(g):
    """参考实现：g 是网络输出的夹爪值（标量或数组，连续值）。返回同形状的数组：> 0 的为 +1.0（闭合），其余为 −1.0（张开）。
    陷阱：用 np.sign（0 会变成 0，环境不认识）；返回整数类型。"""
    return np.where(np.asarray(g, dtype=float) > 0, 1.0, -1.0)  # 0 也算张开；np.sign 会给出 0


def v03_wilson_interval(k, n, z=1.96):
    """参考实现：n 个回合里成功 k 个。返回 (p, lo, hi)，都是 Python float：
        p = k / n
        center = (p + z²/(2n)) / (1 + z²/n)
        half   = z · sqrt(p(1−p)/n + z²/(4n²)) / (1 + z²/n)
        lo, hi = center − half, center + half
    这是 Wilson 区间，k = 0 或 k = n 时也不会退化成长度为 0 的区间（普通的 p ± 1.96·sqrt(p(1−p)/n) 会）。
    例子：k=50, n=100 → (0.5, 约 0.404, 约 0.596)。n ≤ 0 时抛 ValueError。"""
    if n <= 0:
        raise ValueError("n 必须大于 0")
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return float(p), float(center - half), float(center + half)


def v04_mean_std_over_seeds(rates):
    """参考实现：rates 是每个训练种子的成功率列表（例如 [0.62, 0.55, 0.70]）。
    返回 (均值, 标准差)，标准差用总体标准差（ddof=0，与评估脚本一致），都是 Python float。
    陷阱：用 ddof=1 得到的是样本标准差（3 个种子时差别不小）；只有一个种子时标准差应为 0.0。"""
    r = np.asarray(rates, dtype=float)
    return float(r.mean()), float(r.std())                     # ddof=0，与评估脚本一致


def v05_median_steps_success(steps, success):
    """参考实现：steps、success 是等长的列表：每个回合用的步数、是否成功（0/1 或 True/False）。
    返回**只在成功回合里**算的步数中位数（Python float）；没有任何成功时返回 None。
    为什么：失败的回合都停在上限（220 步），算进去会把“成功所需步数”拉向上限，混淆了“快不快”和“成没成功”。"""
    s = [st for st, ok in zip(steps, success) if ok]           # 只看成功的回合
    return float(np.median(s)) if s else None


def v06_mcnemar_p(a_success, b_success):
    """参考实现：a_success、b_success 是两个策略在**同一批**（种子、任务、初始状态）上的结果（0/1），等长。
    只有“结果不同”的配对才提供信息：b = A 成功而 B 失败的个数，c = A 失败而 B 成功的个数。
    返回 (b, c, p)：p 是精确的双侧 McNemar 检验 p 值：
        m = b + c；若 m == 0，p = 1.0；
        否则 p = min(1.0, 2 · Σ_{i=0}^{min(b,c)} C(m, i) · 0.5^m)
    p 小（例如 < 0.05）说明两个策略的差别不太可能只是运气。
    陷阱：把“都成功”“都失败”的配对也算进去；忘了乘 2（双侧）；p 超过 1。提示：math.comb。"""
    a, b_ = np.asarray(a_success).astype(bool), np.asarray(b_success).astype(bool)
    b = int((a & ~b_).sum())                                     # A 成功、B 失败
    c = int((~a & b_).sum())                                     # A 失败、B 成功
    m = b + c
    if m == 0:
        return b, c, 1.0
    tail = sum(math.comb(m, i) for i in range(min(b, c) + 1)) * 0.5 ** m
    return b, c, float(min(1.0, 2 * tail))                       # 双侧


QUIZ_CLOSED_LOOP = {"q1": "C", "q2": "A", "q3": "B", "q4": "D", "q5": "A", "q6": "B", "q7": "C", "q8": "D", "q9": "B", "q10": "B"}
