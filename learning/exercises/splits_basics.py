"""d2-h4 配套练习：按 episode 划分、窗口索引、只用训练集的统计量，拆成 7 道代码小题 + 1 组选择题。

先读笔记：notes/d2-h4-splits-windows.md（为什么按 episode、窗口规则、统计量泄漏、反向测试、容易出错的地方、面试问答）。

怎么做
  1. 从 S01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。
     每题的"背景、例子、提示"都在函数说明里。只用 numpy，几秒钟就能跑完。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_splits_basics.py        # 检查全部，没做的显示"尚未做"
         bash scripts/run.sh python ~/Job/learning/exercises/check_splits_basics.py 1 4    # 只检查 S01、S04
     检查器会告诉你哪一项没过，以及往哪个方向改；它专门用"容易写错"的数据来测。
  3. 实在做不出，先把提示再读一遍、自己在终端里试几行；还是不行再看 splits_basics_answers.py。

这些题分别在练什么（括号里是它在真实代码里的位置，文件在 learning/src/data_windows.py）
  S01  按 episode 的任务内划分；并复现真实的 splits.json     （split_episodes）
  S02  判断一个窗口是否合法（越界、跨 episode、负下标）        （get_window / window_starts）
  S03  窗口总数 Σ max(0, L-H)                                  （window_starts）
  S04  只用训练集的均值和标准差                                （compute_stats）
  S05  零方差维度：浮点陷阱                                    （compute_stats 的 zero_variance_dims）
  S06  只在同一个 episode 内相邻行之间算变化量                 （compute_stats 的 delta_state）
  S07  分区检查：无交集、不遗漏                                （check_splits.py 的第 1 部分）
  S08  8 道选择题                                              （划分与泄漏的判断）
"""
import numpy as np


def s01_split_by_episode(episodes, seed, val_frac=0.15, test_frac=0.15):
    """【S01 任务内按 episode 划分】episodes 是某一个任务的 episode 编号列表（整数）。返回字典
        {"train": [...], "val": [...], "test": [...]}，每个值都是从小到大排好序的 Python int 列表。规则（要与项目里完全一致）：

      1. eps = np.array(sorted(episodes))，rng = np.random.default_rng(seed)，rng.shuffle(eps)（先排序、再打乱）；
      2. n = len(eps)；n_val = max(1, round(val_frac * n))，n_test = max(1, round(test_frac * n))（Python 内置的 round）；
      3. 打乱后的前 n_test 个是测试，接着 n_val 个是验证，其余是训练。

    背景：按 episode 整条分，而不是按帧；先排序再打乱，是为了"同一个种子、不管输入顺序，结果都一样"。
    注意：round 是"银行家舍入"，round(4.5)=4、round(1.5)=2；int(0.15*45)=6，而 round(0.15*45)=round(6.75)=7，两者不同。
    例子：45 个 episode，种子 7 → 训练 31、验证 7、测试 7。
    """
    raise NotImplementedError


def s02_window_ok(episode, start, H):
    """【S02 窗口是否合法】episode 是一维整数数组，第 i 个元素表示第 i 行属于哪个 episode（同一个 episode 的行是连续的一段）。
    判断从第 start 行开始、长度为 H 的窗口（用到第 start 行到第 start+H 行）是否合法：返回 True 当且仅当
    ① start >= 0；② start + H 没有超过最后一行（start + H < len(episode)）；③ 第 start 行和第 start+H 行属于同一个 episode。

    背景：窗口不能跨 episode。因为一个 episode 的行是连续的，只要首尾两行的 episode 编号相同，中间所有行也一定属于它。
    陷阱：Python 的负下标不会报错，episode[-1] 是最后一个元素；如果你不先检查 start >= 0，start=-1 会被悄悄当成"最后一行"。
    例子：episode=[0,0,0,1,1,2]：start=0,H=2 → True；start=1,H=2 → False（第 3 行已是 episode 1）；start=5,H=1 → False（越界）。
    """
    raise NotImplementedError


def s03_n_windows(lengths, H):
    """【S03 窗口总数】lengths 是各个 episode 的长度列表。返回长度为 H 的窗口总数：每个 episode 有 max(0, L - H) 个窗口，加起来。

    背景：长度 L 的 episode，起点可以取 0 到 L-1-H，共 L-H 个；L <= H 时一个也没有，必须按 0 算，不能算成负数。
    例子：lengths=[84, 3, 5]，H=5 → 79 + 0 + 0 = 79（如果把 3-5=-2 也加进去，会得到 77）。
    """
    raise NotImplementedError


def s04_train_only_stats(x, episode, train_eps):
    """【S04 只用训练集的统计量】x 形状 (N, D)，episode 形状 (N,) 是每一行所属的 episode，train_eps 是训练 episode 编号的列表。
    返回 (mean, std)，形状都是 (D,)：只用"属于训练 episode 的那些行"计算（np.mean / np.std，按列，axis=0）。

    背景：验证、测试的数据不能参与统计量的计算，否则就是泄漏。
    提示：mask = np.isin(episode, train_eps) 得到布尔数组；x[mask] 取出训练行。
    """
    raise NotImplementedError


def s05_zero_variance_dims(x, tol=1e-12):
    """【S05 零方差维度】x 形状 (N, D)。返回 Python int 列表：标准差小于 tol 的列的下标（从小到大）。

    背景：整列常数的维度标准差应该是 0，标准化会除以 0。但浮点误差会让常数列（比如整列都是 0.1）算出来的标准差是 1e-17，而不是 0。
          所以不能用 `std == 0` 判断，要和一个很小的阈值比较。
    例子：列 0 整列是 0.1，列 1 在变化，列 2 整列是 3.0 → [0, 2]；一列真实但很小的变化（标准差 1e-6）不算零方差。
    """
    raise NotImplementedError


def s06_within_episode_deltas(state, episode):
    """【S06 同 episode 内的变化量】state 形状 (N, D)，episode 形状 (N,)（同一个 episode 的行连续）。
    返回形状 (M, D) 的数组：所有"第 i 行与第 i+1 行属于同一个 episode"的 state[i+1] - state[i]，按 i 从小到大。M = N - episode 个数。

    背景：直接用 state[1:] - state[:-1] 会把"上一个 episode 的最后一帧 → 下一个 episode 的第一帧"也当成一次变化，
          那是一个巨大的、没有意义的跳变，会把标准差拉得很大。
    提示：same = episode[1:] == episode[:-1]；(state[1:] - state[:-1])[same]。
    """
    raise NotImplementedError


def s07_partition_checks(parts, all_episodes):
    """【S07 分区检查】parts 是字典 {"train": [...], "val": [...], "test": [...]}（episode 编号列表），all_episodes 是全部 episode 编号列表。
    返回 (disjoint, complete)，两个 Python bool：
      disjoint：train / val / test 两两没有交集；
      complete：三个分区合起来恰好等于 all_episodes（不多不少）。
    背景：这是 check_splits.py 里最基础的两项断言。交集非空 = 泄漏；合起来不等于全集 = 有遗漏或混进了不存在的 episode。
    提示：用 set 的 & 和 |。
    """
    raise NotImplementedError


# ============================================================ 选择题：划分与泄漏的判断
# 把 A、B、C 或 D 填进下面字典（字符串，如 "B"）。检查器答对了会解释为什么，答错了给一个思考方向。
# 题目：
#
# q1  为什么按 episode 划分，而不是按帧随机划分？
#     A. 相邻帧几乎一样，按帧划分会让同一条轨迹同时出现在训练和验证里，验证成绩虚高
#     B. 速度更快     C. 帧太多     D. 没有区别
#
# q2  用同一个种子重新划分，得到和 splits.json 完全相同的分区。这说明什么？
#     A. 划分是合理的     B. 验证集足够大
#     C. 代码是确定的（可复现），但不能说明划分本身合理
#     D. 没有泄漏
#
# q3  为什么两个任务各自划分（分层），而不是混在一起随机分？
#     A. 保证每个任务在验证和测试里都有代表，不会因为随机而让某个任务整个缺席
#     B. 更快     C. 验证集会更大     D. 不需要种子
#
# q4  episode 长度 L=84，窗口长度 H=5，有多少个窗口？
#     A. 84     B. 80     C. 78
#     D. 79（起点取 0 到 L-1-H，共 L-H 个）
#
# q5  把验证集也算进均值和标准差再做标准化，问题是什么？
#     A. 没问题，数据更多更准     B. 只影响速度
#     C. 训练时已经"看到"了验证集的信息（泄漏），验证成绩偏好看
#     D. 会让标准差变为 0
#
# q6  为什么要对断言做"反向测试"（故意制造错误，看断言会不会报警）？
#     A. 为了让测试数量更多            B. 没有意义            C. 因为断言必须用 try 包住
#     D. 一个永远不会失败的断言（比如写成 `... or True`）等于没有断言，只有故意制造错误才能证明它真的抓得住
#
# q7  示教 episode 的测试分区，和闭环仿真的测试 init 池，是什么关系？
#     A. 同一个东西
#     B. 不同：前者是离线数据里留出的 episode，后者是仿真里官方初始状态划出的池；报告时要写明指的是哪一个
#     C. 后者是前者的子集     D. 都可以拿来调参
#
# q8  每个任务的验证集只有 7 个 episode。报告结果时应该怎么做？
#     A. 不用说明     B. 当作精确值
#     C. 说明样本少、数字会晃（可以用按 episode 重抽样的区间），划分也只用了一个种子
#     D. 换一个更好看的验证集
QUIZ_SPLITS = {"q1": None, "q2": None, "q3": None, "q4": None, "q5": None, "q6": None, "q7": None, "q8": None}
