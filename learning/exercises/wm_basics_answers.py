"""wm_basics.py 的参考答案。先自己做，做完再对照。"""
import numpy as np


def g01_can_attend(q_step, q_kind, k_step, k_kind):
    """参考实现：序列 = [任务] + 每一步的 [画面格 ×16, 状态, 动作]。判断“查询 token”能否看到“键 token”。
    参数：q_step、k_step 是步号（任务 token 的步号记为 -1）；q_kind、k_kind ∈ {"task", "img", "state", "act"}。
    规则：
      - 任何 token 都能看到任务 token；
      - 能看到所有更早步（k_step < q_step）的任何 token；
      - 同一步里：画面、状态 token 能互相看到（同一时刻的观测是一起拿到的）；动作 token 能看到同一步的画面、状态和它自己；
        但画面、状态 token **看不到**同一步的动作（否则意图头在状态位置预测动作时就看到了答案）；
      - 看不到任何更晚步（k_step > q_step）的 token；
      - 任务 token 自己只能看到任务 token。
    返回 bool。
    陷阱：按“每个 token 只看前面的 token”写成纯逐 token 因果（同一步的画面格之间、画面看状态就被挡掉了）；
          让状态看到同一步的动作；动作看不到自己。"""
    if k_kind == "task":
        return True                                   # 任务 token 谁都能看
    if q_kind == "task":
        return False                                  # 任务 token 只看自己
    if k_step < q_step:
        return True                                   # 更早的步：全部可见
    if k_step > q_step:
        return False                                  # 未来：不可见
    if k_kind in ("img", "state"):
        return True                                   # 同一步的观测：画面、状态、动作 token 都能看
    return q_kind == "act"                            # 同一步的动作：只有动作 token 自己能看


def g02_token_positions(n_steps, n_cells=16):
    """参考实现：序列第 0 个是任务 token，之后每一步依次是 n_cells 个画面格、1 个状态、1 个动作。
    返回 (img, state, act)：img 形状 (n_steps, n_cells)，state、act 形状 (n_steps,)，都是 numpy 整数数组。
    例子：n_steps=2、n_cells=16 → img[0] = 1..16，state[0] = 17，act[0] = 18，img[1] 从 19 开始。
    陷阱：忘了任务 token 占掉的第 0 位；每步的长度算成 n_cells + 1。"""
    per = n_cells + 2                                 # 画面格 + 状态 + 动作
    base = 1 + per * np.arange(n_steps)               # 第 0 位是任务 token
    img = base[:, None] + np.arange(n_cells)[None]
    return img, base + n_cells, base + n_cells + 1


def g03_intent_mask(t, n_branch_actions, point_src, branch_kind, chunk=16):
    """参考实现：一条分支序列 = 前缀（来源轨迹的前 t 个动作）+ 分支里的 n_branch_actions 个动作
    （前 chunk 个是动作块，之后是 BC 接着跑）。返回长度 t + n_branch_actions 的 bool 数组：哪些步的动作能当意图头的标签。
    规则（用户定的 U9）：只有“示教者会这么做”的动作才是标签——
      - 前缀：point_src == "replay"（来自示教重放）时是示教动作；"bc"（来自 BC 前缀）时不是；
      - 分支：只有 point_src == "replay" 且 branch_kind == "control" 时，动作块（前 chunk 步）是原示教动作；
        扰动块（translate、gripper、noise、random、bc）和 BC 接着跑的部分都不是。
    陷阱：把扰动块当标签（WM 会以为示教者会“故意偏 2 cm”）；把 BC 接续当标签；BC 分支点的前缀也当成示教。"""
    m = np.zeros(t + n_branch_actions, dtype=bool)
    if point_src == "replay":
        m[:t] = True                                  # 前缀来自示教重放
        if branch_kind == "control":
            m[t:t + min(chunk, n_branch_actions)] = True   # 对照块 = 原示教动作
    return m


def g04_window_starts(seq_len, T, H, branch_t=None):
    """参考实现：从长 seq_len 的序列里取长 T 的窗口，返回所有合法起点（升序 list）。
      - 普通序列（branch_t 为 None）：起点 0 .. seq_len − T；如果 seq_len < T，只有起点 0（末尾补齐）。
      - 分支序列（branch_t = 分支点在序列里的下标）：起点下限是 max(0, branch_t − H)（窗口至少带着分支点前的 H 步，
        更早的窗口全在前缀里，和示教重放的窗口重复）；上限仍是 seq_len − T（但不小于下限）。
    例子：seq_len=69、T=24、H=8、branch_t=20 → 12 .. 45，共 34 个。
    陷阱：分支序列也从 0 开始（重复取前缀）；上限写成 seq_len − T − 1（少一个）或 seq_len − T + 1（越界）。"""
    lo = 0 if branch_t is None else max(0, branch_t - H)
    hi = max(lo, seq_len - T)
    return list(range(lo, hi + 1))


def g05_copy_baseline(feats, K):
    """参考实现：feats：(L, D) 一条轨迹的特征。最笨的预测：往后 k 步的特征 = 现在的特征。
    返回长度 K 的数组：第 k−1 个元素 = 对所有起点 t（要求 t + K ≤ L − 1，各个 k 用同一批起点）取
    mean((feats[t+k] − feats[t])²) 的平均（对 D 维也取平均）。
    例子：feats 每步加 1（一维）→ [1, 4, 9, ...]。
    陷阱：和 feats[t+k−1] 比（那是一步误差，不随 k 增长）；不同的 k 用了不同的起点集合；取了范数而不是平方的平均。"""
    f = np.asarray(feats, dtype=float)
    if f.ndim == 1:
        f = f[:, None]
    starts = np.arange(0, len(f) - K)                 # t + K ≤ L − 1
    return np.array([np.mean((f[starts + k] - f[starts]) ** 2) for k in range(1, K + 1)])


def g06_match_accuracy(pred, true, group):
    """参考实现：同一个分支点（group 相同）有几条分支：pred[i] 是 WM 用分支 i 的动作预测的未来（展平成向量），
    true[i] 是分支 i 的真实未来。对每个 i：在同组的分支 j 里找 ‖pred[i] − true[j]‖ 最小的 j，j == i 算对。
    只有 1 条分支的组跳过。返回正确的比例（float）。
    含义：只用示教训练、不看动作的 WM，同一历史下几条分支的预测几乎一样，只能靠运气选对（4 条时约 25%）。
    陷阱：在所有分支里找最近的（跨组）；拿 pred 和 pred 比。"""
    pred, true, group = np.asarray(pred, float), np.asarray(true, float), np.asarray(group)
    hits = []
    for g in np.unique(group):
        ids = np.where(group == g)[0]
        if len(ids) < 2:
            continue
        for i in ids:
            d = np.linalg.norm(pred[i][None] - true[ids], axis=1)    # 只在同组里找
            hits.append(ids[int(np.argmin(d))] == i)
    return float(np.mean(hits))


def g07_pair_rank_acc(score, label, group):
    """参考实现：同一个分支点（group 相同）里，取所有 (i, j) 对：label[i] = 1（碗真的被抬起来）、label[j] = 0。
    WM 预测的抬起高度 score[i] > score[j] 记 1，相等记 0.5，否则 0；返回平均。没有这样的对 → 返回 None。
    为什么只比同组：不同分支点的局面不同，跨组比较混进了“哪个局面更容易抬”，不再是“这个动作会不会抬起来”。随机 = 0.5。
    陷阱：跨组配对；相等记成 0 或 1。"""
    score, label, group = np.asarray(score, float), np.asarray(label).astype(bool), np.asarray(group)
    vals = []
    for g in np.unique(group):
        ids = np.where(group == g)[0]
        for i in ids[label[ids]]:
            for j in ids[~label[ids]]:
                vals.append(1.0 if score[i] > score[j] else 0.5 if score[i] == score[j] else 0.0)
    return float(np.mean(vals)) if vals else None


QUIZ_WM = {"q1": "B", "q2": "A", "q3": "C", "q4": "D", "q5": "A", "q6": "B", "q7": "D", "q8": "C", "q9": "B", "q10": "C",
           "q11": "B", "q12": "C", "q13": "D", "q14": "C", "q15": "A", "q16": "B", "q17": "D", "q18": "C", "q19": "A"}


def g09_sample_error_split(samples, target):
    """参考实现：samples：(R, D)，同一个输入采样 R 次得到的预测；target：(D,) 真实值。返回三个 float：
      single  = 每个样本与真实值的均方误差，再对 R 个样本取平均        mean_r mean_d (samples[r] − target)²
      mean    = 先把 R 个样本平均成一个预测，再算它的均方误差         mean_d (s̄ − target)²
      spread  = 样本围绕自己平均值的离散                            mean_r mean_d (samples[r] − s̄)²
    恒有 single = mean + spread（把 samples[r] − target 拆成 (samples[r] − s̄) + (s̄ − target)，交叉项平均为 0）。
    所以“单次采样”的均方误差总比“取平均”大出一个离散项——扩散模型按单次采样比均方误差天生吃亏。
    例子：samples = [[0], [2]]、target = [1] → single 1、mean 0、spread 1。
    陷阱：spread 用 ddof=1 的样本方差（恒等式就对不上）；拿样本和样本比、和真实值比弄混。"""
    samples, target = np.asarray(samples, float), np.asarray(target, float)
    m = samples.mean(0)
    single = float(((samples - target) ** 2).mean())
    mean = float(((m - target) ** 2).mean())
    spread = float(((samples - m) ** 2).mean())
    return single, mean, spread


def g10_x0_error_gain(alpha_bar):
    """参考实现：扩散在噪声时刻 t：x_t = √ᾱ·x0 + √(1−ᾱ)·ε。模型预测噪声 ε̂，反推干净画面
    x0̂ = (x_t − √(1−ᾱ)·ε̂) / √ᾱ。于是 x0̂ − x0 = −√(1−ᾱ)/√ᾱ · (ε̂ − ε)：噪声预测的误差被乘上 √((1−ᾱ)/ᾱ)。
    返回这个放大倍数（alpha_bar 可以是数或 numpy 数组，返回同形状）。
    例子：ᾱ = 0.5 → 1；ᾱ = 1e-5（我们采样器最初的起点 t = 1）→ 约 316；ᾱ = 6.06e-3（t = 0.95）→ 约 12.8。
    陷阱：分母忘了开方（ᾱ = 1e-5 时会得到约 10 万）；写成 √ᾱ/√(1−ᾱ)（倒过来）。"""
    ab = np.asarray(alpha_bar, float)
    out = np.sqrt((1 - ab) / ab)
    return float(out) if out.ndim == 0 else out
