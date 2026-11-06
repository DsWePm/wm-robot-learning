"""d2-h2 配套练习：示教数据审计里用到的核心写法，拆成 7 道代码小题 + 1 组选择题。

先读笔记：notes/d2-h2-data-audit.md（审计查什么、动作怎么判断是增量、对齐怎么做、容易出错的地方、面试问答）。

怎么做
  1. 从 A01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。
     每题的"背景、例子、提示"都在函数说明里。只用 numpy / pandas，几秒钟就能跑完。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_data_audit_basics.py        # 检查全部，没做的显示"尚未做"
         bash scripts/run.sh python ~/Job/learning/exercises/check_data_audit_basics.py 2 6    # 只检查 A02、A06
     检查器会告诉你哪一项没过，以及往哪个方向改；它专门用"容易写错"的数据来测。
  3. 实在做不出，先把提示再读一遍、自己在终端里试几行；还是不行再看 data_audit_basics_answers.py。

这些题分别在练什么（括号里是它在审计脚本 scripts/audit_episode.py 里的位置）
  A01  把 parquet 里"每格一个小数组"的列叠成矩阵          （读取 state / action）
  A02  时间戳检查：float32 要用容差                        （2. 索引与时间）
  A03  有限值 + 范围检查：NaN 陷阱                         （3. 有限值与范围）
  A04  夹爪取值统计与翻转次数                              （3. 夹爪与连续控制分开）
  A05  逐维相关系数                                        （4. 各维含义）
  A06  动作与状态变化的"滞后配对"：负下标陷阱              （5. 对齐）
  A07  判断动作是"增量"还是"绝对位置"                      （4. 各维含义）
  A08  8 道选择题：结论怎么写、局限在哪                    （审计卡的措辞）
"""
import numpy as np
import pandas as pd


def a01_stack_cells(column):
    """【A01 把"每格一个数组"的列叠成矩阵】column 是 pandas 的 Series，每个格子是一个形状 (D,) 的 numpy 数组（float32）。
    返回形状 (N, D)、类型 float64 的二维数组（N 是行数）。

    背景：parquet 里的 `observation.state` 这类列，每一行的格子本身就是一个数组。直接 `column.values` 得到的是
          "对象数组"（形状只有 (N,)，里面装着 N 个数组），没法直接做数学运算。要先叠成真正的二维矩阵。
    例子：8 行、每格 3 个数 → 形状 (8, 3)。
    提示：np.stack(column.to_numpy()) 把一串形状相同的数组叠起来；再 .astype(np.float64)。
    """
    raise NotImplementedError


def a02_timestamps_ok(ts, fps, atol=1e-4):
    """【A02 时间戳检查】ts 是一维时间戳数组（可能是 float32）。返回 True 当且仅当：
    ① 第一个时间戳约等于 0（误差不超过 atol）；② 相邻时间戳的间隔都约等于 1/fps（误差不超过 atol）。只有一个元素时只检查①。

    背景：float32 无法精确表示 0.1，相邻时间戳之差会是 0.0999999 或 0.1000001 这类数；用 `==` 比较几乎一定会误判。
          要用"带容差的比较"。
    提示：np.allclose(np.diff(ts), 1 / fps, atol=atol, rtol=0)；别忘了结果要转成 Python 的 bool。
    """
    raise NotImplementedError


def a03_finite_in_range(a, lo, hi):
    """【A03 有限值 + 范围检查】a 是任意形状的浮点数组。返回 True 当且仅当：没有 NaN、没有 ±inf，并且所有数都在 [lo, hi] 之内（含两端）。

    背景：NaN 与任何数比较都为"假"。所以 `((a < lo) | (a > hi)).any()` 对含 NaN 的数据会得到 False，
          "没有越界"被误判为通过。必须单独、先检查有限性。
    例子：[0.5, nan, 0.2]，lo=-1, hi=1 → False；[−1.0, 1.0] → True（含端点）；[1.0000001] → False。
    提示：np.isfinite(a).all() and a.min() >= lo and a.max() <= hi。
    """
    raise NotImplementedError


def a04_gripper_summary(grip):
    """【A04 夹爪取值统计】grip 是一维数组（夹爪动作）。返回字典：
        {"counts": {取值(float): 出现次数(int), ...},     # 例如 {-1.0: 45, 1.0: 39}
         "flips": 相邻两帧取值不同的次数(int),
         "only_pm1": 取值是否只有 -1 和 +1(bool)}
    例子：[-1,-1,1,1,1,-1] → counts {-1.0: 3, 1.0: 3}，flips 2，only_pm1 True。（一次抓取、一次释放 = 翻转 2 次）
    背景：夹爪是开关量，要和连续动作分开统计；翻转次数能一眼看出这条示教里抓/放了几次。
    提示：np.unique(grip, return_counts=True)；(np.diff(grip) != 0).sum()。
    """
    raise NotImplementedError


def a05_diag_corr(a, b):
    """【A05 逐维相关系数】a、b 形状都是 (N, D)。返回形状 (D,) 的数组：第 i 个数 = a 的第 i 列与 b 的第 i 列的皮尔逊相关系数。

    背景：判断"动作的第 i 维是否对应位置的第 i 维的变化"，要的是同一维对同一维的相关，不是所有列两两之间的相关。
          `np.corrcoef(a, b)` 会给出一个 (2D, 2D) 的大矩阵——你需要的只是其中"a 的第 i 列对 b 的第 i 列"那几个格子。
    例子：b = 2*a + 一点噪声 → 对应维相关接近 1；b = -a → -1；两列互相独立 → 接近 0。
    提示：for i in range(D): np.corrcoef(a[:, i], b[:, i])[0, 1]。
    """
    raise NotImplementedError


def a06_lagged_pairs(a, d, k):
    """【A06 滞后配对】a 形状 (L, D)：L 帧的动作；d 形状 (L-1, D)：L-1 个状态变化，d[j] = s_{j+1} - s_j。
    返回 (a_sel, d_sel)：把 a[t] 与 d[t+k] 配成一对，t 取遍所有"t 和 t+k 都没有越界"的值（0 <= t < L 且 0 <= t+k < L-1），按 t 从小到大。
    k 可以是负数。没有合法配对时返回两个形状 (0, D) 的数组。

    背景：k=0 表示 a_t 对应 s_t→s_{t+1}；k=1 表示 a_t 对应更晚一步的变化。比较不同 k 下的相关，就能看出动作"约滞后几步"。
    陷阱：Python 的负下标不会报错！d[-1] 是最后一个元素。如果你不检查 t+k >= 0，k=-1、t=0 时会悄悄配上 d 的最后一个元素。
    例子：L=6：k=1 → t=0..3，配 d[1..4]；k=-1 → t=1..5，配 d[0..4]。
    提示：先用列表推导算出合法的 t：[t for t in range(L) if 0 <= t + k < len(d)]，再用这个下标取 a 和 d。
    """
    raise NotImplementedError


def a07_looks_like_delta(action, state):
    """【A07 动作是增量还是绝对位置】action、state 形状都是 (N, 3)（动作前 3 维、末端位置）。
    只用前 N-1 行的动作 action[:-1]，比较两种逐维相关的绝对值平均：
        c_delta = 动作与"位置变化 state[1:] - state[:-1]"的逐维相关
        c_level = 动作与"位置本身 state[:-1]"的逐维相关
    返回 Python bool：c_delta 的绝对值平均 > c_level 的绝对值平均，则认为是"增量控制"（True），否则是"绝对位置控制"（False）。
    请调用你自己的 a05_diag_corr。

    背景：增量控制下，动作决定"位置动了多少"，所以与位置变化相关很高；绝对控制下，动作就是"位置应该在哪"，与位置本身相关很高。
    局限（要知道）：这是启发式的相关性证据，不是严格证明；动作序列很平滑时能区分得开，动作是独立随机数时可能误判。
    """
    raise NotImplementedError


# ============================================================ 选择题：结论怎么写、局限在哪
# 把 A、B、C 或 D 填进下面字典（字符串，如 "B"）。检查器答对了会解释为什么，答错了给一个思考方向。
# 题目：
#
# q1  时间戳是 float32。怎样判断相邻间隔恒为 0.1 秒？
#     A. np.diff(ts) == 0.1       B. 取前几个看一眼
#     C. 用带容差的比较，如 np.allclose(np.diff(ts), 0.1, atol=1e-4, rtol=0)      D. 转成字符串比较
#
# q2  动作前 3 维与位置变化的相关是 0.92 / 0.97 / 0.98，与位置本身的相关是 -0.54 / -0.79 / -0.15。最合适的结论是？
#     A. 绝对位置控制
#     B. 前 3 维是增量控制（基本确认，是相关性证据，不是严格证明）
#     C. 数据有错             D. 相关系数没有意义
#
# q3  动作与位置变化的相关：k=0 是 0.946，k=+1 是 0.963（最高），k=+2 是 0.953。审计卡里最合适的写法是？
#     A. 动作错位了一帧，应整体前移     B. 动作严格对应 t→t+1
#     C. k=+1 最高，所以以后一律用 t+1 配对
#     D. 索引约定 t→t+1，实测效果约滞后一步；滞后原因未验证
#
# q4  为什么不能只用一个相关系数来判断动作与状态的对齐？
#     A. 动作序列很平滑，错误的对齐也可能得到较高的相关，所以要比较不同滞后下的整条曲线
#     B. 相关系数计算太慢         C. 相关系数只能是正数         D. 只能用 k=0
#
# q5  为什么一条 episode 的最后一帧动作不参与单步预测？
#     A. 它的值是 0     B. 它没有对应的下一状态 s_{t+1}     C. 它是噪声     D. 要留作测试
#
# q6  审计卡写"19 项检查全部通过，其中有几项的阈值是我定的（如轴角范数接近 π，允许误差 0.3）"。这提醒我们：
#     A. 通过的检查都是严格检验
#     B. 阈值可以调到通过为止
#     C. 要区分"严格检验"和"合理性检查"，自定的阈值要在报告里写明
#     D. 阈值不重要
#
# q7  a0、a2 在 ±0.9375 处有平台，91 条 episode 里分别有 397、1078 帧恰好等于它，其余 4 维一帧也没有。能写"遥操作设备把动作截断了"吗？
#     A. 能，这很显然           B. 平台是 bug，应该删掉这些帧          C. 没有意义
#     D. 平台是统计到的事实；成因（缩放或截断）没有验证，只能写"原因未验证"，并说明对模型的可能影响
#
# q8  只逐项审计了 1 条 episode，有什么风险？怎么补救？
#     A. 没有风险                      B. 补救：再多看一条
#     C. 其他 episode 可能有问题；补救：对全部 episode 做合法性扫描，并把扫描脚本存进仓库
#     D. 补救：把其余的 episode 删掉
QUIZ_AUDIT = {"q1": None, "q2": None, "q3": None, "q4": None, "q5": None, "q6": None, "q7": None, "q8": None}
