"""配套练习：D4 扰动分支（关键时刻、平移偏置、夹爪翻转、噪声的累积、前缀检查、抬起高度的基准）——6 道代码小题 + 1 组选择题。

先读：
  notes/d4-branches.md
  notes/concept-branch-design-issues.md
  ../reports/d4-branches.md

怎么做
  1. 从 K01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。只用 numpy 和 Python 标准库。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_branching_basics.py        # 检查全部
         bash scripts/run.sh python ~/Job/learning/exercises/check_branching_basics.py 1 5    # 只检查 K01、K05
  3. 实在做不出，先把提示再读一遍；还是不行再看 branching_basics_answers.py。

这些题分别在练什么
  K01  从示教动作里找抓取、松开时刻             （分支点放在关键时刻之前）
  K02  平移偏置：想让末端偏 d 厘米，动作要加多少  （动作值 → 厘米的换算）
  K03  夹爪翻转窗口                               （提前闭合、该闭不闭、中途松开）
  K04  噪声累积：独立噪声 vs 整块偏置             （为什么独立噪声产生不了“另一种做法”）
  K05  分支点前缀检查                             （碗在开头会下落 7 cm：基准取落稳之后）
  K06  抬起高度的基准                             （松开前的分支点上碗已经被抬着）
  K07  选择题
"""
import numpy as np


def k01_gripper_keypoints(actions):
    """【K01 关键时刻】actions：(L, 7) 示教动作，第 7 维（下标 6）是夹爪命令，> 0 表示闭合，≤ 0 表示张开。
    返回 (grasp, release)，都是 Python int 或 None：
      grasp   = 第一次“闭合”的那一步下标：从张开变成闭合的那一步；如果第 0 步就是闭合，grasp = 0；从没闭合过 → None
      release = grasp 之后，最后一次从闭合变成张开的那一步下标；没有 → None
    例子：夹爪命令 [-1, -1, 1, 1, -1] → (2, 4)；[-1, 1, -1, 1, 1, -1, -1] → (1, 5)（有的示教反复抓，取第一次抓、最后一次放）。
    陷阱：下标差一（np.diff 的结果比原数组短 1）；取了第一次松开而不是最后一次；没处理“一开始就闭合”。
    """
    raise NotImplementedError


def k02_translate_bias(offset_cm, direction, gain_cm_per_unit=(17.8, 19.7, 19.4)):
    """【K02 平移偏置】想让末端在一个 16 步的动作块内沿 direction 方向偏 offset_cm 厘米。
    实测：恒定动作 1.0 连续 16 步，末端沿 x、y、z 分别移动 gain_cm_per_unit 厘米（近似线性）。
    返回长度 3 的数组：每步要加在位置 3 维上的恒定偏置（动作单位）= offset_cm × 单位方向 / gain（逐维相除）。
    例子：offset_cm=1.78、direction=(1,0,0) → [0.1, 0, 0]。
    陷阱：direction 没有先归一化（例如 (3,4,0) 要变成 (0.6,0.8,0)）；乘了 gain 而不是除以 gain。
    """
    raise NotImplementedError


def k03_flip_window(chunk, start, length):
    """【K03 夹爪翻转】chunk：(n, 7) 动作块。把第 start .. start+length-1 步的夹爪命令（下标 6）取反，返回新数组；
    其他维度、窗口外的步都不变；**不能修改传进来的 chunk**。
    陷阱：直接在原数组上改（调用者手里的基础块被悄悄改掉，后面的分支都会受影响）；把整行都取反。
    """
    raise NotImplementedError


def k04_cumulative_std(sigma, n, correlated):
    """【K04 噪声累积】每一步给位置加一个噪声，n 步之后累积位移的标准差是多少？
      correlated=False：每步独立、标准差 sigma → 累积标准差 sigma·√n
      correlated=True ：整块用同一个值（标准差 sigma）→ 累积标准差 sigma·n
    返回 Python float。例子：sigma=0.1、n=16 → 独立 0.4，整块 1.6。
    这就是为什么“每步独立加噪声”只让轨迹抖一抖，产生不了“另一种做法”。
    """
    raise NotImplementedError


def k05_prefix_ok(kind, t, bowl, eef, success, rest=5):
    """【K05 前缀检查】判断分支点 t 的前缀是否合理，返回 Python bool。
    bowl、eef：(T, 3) 碗和末端的位置轨迹（米）；success：(T,) 布尔；rest：碗落稳后的下标。
      任何类型：success[t] 为真 → 不合理（任务已经完成，没有分支的意义）
      kind == "grasp"  ：碗相对 bowl[rest] 的移动（三维距离）< 0.01 米
      kind == "release"：碗比 bowl[rest] 高 0.02 米以上，且碗与末端的距离 < 0.08 米
      其他 kind        ：合理
    陷阱：用 bowl[0] 当基准——官方初始状态里碗悬在空中，开头 3 步会下落约 7 cm（实测），用 bowl[0] 会把所有抓取前的分支点都判成“碗被碰过”。
    """
    raise NotImplementedError


def k06_lift_outcome(bowl_z, z_rest, lift_thr=0.03):
    """【K06 抬起高度】bowl_z：(T,) 一条分支里碗的高度（米）；z_rest：碗落稳后放在桌上的高度。
    返回 (max_lift_cm, lifted)：max_lift_cm = max(bowl_z − z_rest) × 100（Python float），lifted = 最大抬起 ≥ lift_thr（Python bool）。
    陷阱：用 bowl_z[0]（分支第一帧）当基准——松开前的分支点上碗已经被抬着，抬起高度会被算成 0。
    """
    raise NotImplementedError


# 【K07 选择题】把你的答案（"A"/"B"/"C"/"D"）填进 QUIZ_BRANCH。
# q1  为什么“碗动没动”要和第 5 步比，而不是和第 0 步比？
#     A. 第 0 步的画面还没渲染好
#     B. 官方初始状态里碗悬在空中，开头约 3 步会下落约 7 cm，第 0 步不是碗在桌上的位置
#     C. 示教前 5 步的动作是错的
#     D. 为了少算几步
# q2  为什么分支点放在抓取时刻之前 0–24 步，而不是正好在抓取那一步？
#     A. 抓取那一步的画面不清楚
#     B. 抓取那一步不能保存状态
#     C. 在决定之前换动作，后果差别最大（抓住或抓空）；正好在抓取那一刻，碗已经被夹住，多数动作的后果差不多
#     D. 为了让分支更短
# q3  为什么“另一种做法”用整块平移偏置，而不是每步独立加噪声？
#     A. 独立噪声的累积只按 √n 增长，整块偏置按 n 增长；独立噪声只让轨迹抖一抖
#     B. 独立噪声会让仿真崩溃
#     C. 平移偏置不需要随机数
#     D. 独立噪声会改变夹爪
# q4  每条分支的 prefix_bitexact 都是 1，说明什么？
#     A. 每条分支的后果都一样
#     B. GPU 渲染没有任何噪声
#     C. 示教被完美复现
#     D. reset 后按记录的动作重放，能逐位回到分支点的状态——同一个分支点的几条分支确实从同一个状态出发
# q5  为什么扰动块（16 步）之后还要让 BC 接着跑 32 步？
#     A. 为了让每条分支都成功
#     B. 抓空、滑落这类后果要过几步才显现；而且以后 k 只要 ≤ 48 都能用；动作都被记录，谁控制都是有效的“动作 → 后果”
#     C. 因为 BC 比示教好
#     D. 为了多存一些画面
# q6  为什么 WM 的训练画面全部用我们自己渲染的（示教也重放渲染）？
#     A. 数据集的画面分辨率不够
#     B. 我们的渲染更好看
#     C. 若示教用数据集画面、扰动分支用我们的渲染，“画面风格”就和“是否扰动过”完全对应，WM 可能靠画面风格走捷径
#     D. 数据集的画面没有动作
# q7  意图头（预测动作）的标签用哪些步？
#     A. 所有步
#     B. 只有扰动块的步
#     C. 只有 BC 接着跑的步
#     D. 只有执行示教动作的步（前缀和重放分支点的 control 块）；扰动、BC 的步要掩掉
# q8  BC 接着跑的那 32 步是闭环的，GPU 渲染的微小噪声会让它重跑时不完全一样。这条分支还能用吗？
#     A. 能：记录下来的动作和它们的真实后果仍然是有效的“动作 → 后果”数据，只是闭环部分不能逐位重现
#     B. 不能，必须全部丢掉
#     C. 只能用前 16 步
#     D. 只有成功的分支能用
# q9  在某类分支点上，扰动分支的后果类别几乎总和对照分支一样（例如快放下的时候）。这说明什么？
#     A. 扰动代码写错了
#     B. 在这个阶段，这些扰动不改变结果，这类分支提供的“反事实信息”少；信息主要集中在后果容易被改变的阶段
#     C. WM 不需要这类数据
#     D. 应该加大扰动直到全部失败
# q10 测试分区（每个任务 7 条示教）上的分支用来做什么？
#     A. 和训练分支混在一起训练 WM
#     B. 调学习率
#     C. 作为 WM 的反事实测试集：WM 从没见过这些示教，用来检验它是否学会“动作 → 后果”
#     D. 不用，丢掉
QUIZ_BRANCH = {"q1": None, "q2": None, "q3": None, "q4": None, "q5": None,
               "q6": None, "q7": None, "q8": None, "q9": None, "q10": None}
