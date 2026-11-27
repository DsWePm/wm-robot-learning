"""splits_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_splits_basics.py --file ~/Job/learning/exercises/splits_basics_answers.py
"""
import numpy as np


def s01_split_by_episode(episodes, seed, val_frac=0.15, test_frac=0.15):
    """参考实现：episodes 是某一个任务的 episode 编号列表（整数）。返回字典
        {"train": [...], "val": [...], "test": [...]}，每个值都是从小到大排好序的 Python int 列表。规则（要与项目里完全一致）："""
    rng = np.random.default_rng(seed)
    eps = np.array(sorted(int(e) for e in episodes))        # 先排序：输入顺序不同，结果也一样
    rng.shuffle(eps)
    n = len(eps)
    n_val, n_test = max(1, round(val_frac * n)), max(1, round(test_frac * n))
    return {"test": sorted(int(e) for e in eps[:n_test]),                       # 先取测试，再取验证，其余训练
            "val": sorted(int(e) for e in eps[n_test:n_test + n_val]),
            "train": sorted(int(e) for e in eps[n_test + n_val:])}


def s02_window_ok(episode, start, H):
    """参考实现：episode 是一维整数数组，第 i 个元素表示第 i 行属于哪个 episode（同一个 episode 的行是连续的一段）。
    判断从第 start 行开始、长度为 H 的窗口（用到第 start 行到第 start+H 行）是否合法：返回 True 当且仅当
    ① start >= 0；② start + H 没有超过最后一行（start + H < len(episode)）；③ 第 start 行和第 start+H 行属于同一个 episode。"""
    episode = np.asarray(episode)
    if start < 0 or start + H >= len(episode):                                      # 先排除负下标和越界
        return False
    return bool(episode[start] == episode[start + H])                               # 首尾同属一个 episode，中间也一定同属


def s03_n_windows(lengths, H):
    """参考实现：lengths 是各个 episode 的长度列表。返回长度为 H 的窗口总数：每个 episode 有 max(0, L - H) 个窗口，加起来。"""
    return int(sum(max(0, int(L) - H) for L in lengths))                            # L <= H 的 episode 按 0 算


def s04_train_only_stats(x, episode, train_eps):
    """参考实现：x 形状 (N, D)，episode 形状 (N,) 是每一行所属的 episode，train_eps 是训练 episode 编号的列表。
    返回 (mean, std)，形状都是 (D,)：只用"属于训练 episode 的那些行"计算（np.mean / np.std，按列，axis=0）。"""
    mask = np.isin(episode, train_eps)                                              # 只取训练 episode 的行
    return x[mask].mean(axis=0), x[mask].std(axis=0)


def s05_zero_variance_dims(x, tol=1e-12):
    """参考实现：x 形状 (N, D)。返回 Python int 列表：标准差小于 tol 的列的下标（从小到大）。"""
    return [int(i) for i in np.where(x.std(axis=0) < tol)[0]]                       # 用阈值，不用 == 0


def s06_within_episode_deltas(state, episode):
    """参考实现：state 形状 (N, D)，episode 形状 (N,)（同一个 episode 的行连续）。
    返回形状 (M, D) 的数组：所有"第 i 行与第 i+1 行属于同一个 episode"的 state[i+1] - state[i]，按 i 从小到大。M = N - episode 个数。"""
    same = episode[1:] == episode[:-1]                                              # 相邻两行属于同一个 episode 才算
    return (state[1:] - state[:-1])[same]


def s07_partition_checks(parts, all_episodes):
    """参考实现：parts 是字典 {"train": [...], "val": [...], "test": [...]}（episode 编号列表），all_episodes 是全部 episode 编号列表。
    返回 (disjoint, complete)，两个 Python bool：
      disjoint：train / val / test 两两没有交集；
      complete：三个分区合起来恰好等于 all_episodes（不多不少）。
    背景：这是 check_splits.py 里最基础的两项断言。交集非空 = 泄漏；合起来不等于全集 = 有遗漏或混进了不存在的 episode。
    提示：用 set 的 & 和 |。"""
    tr, va, te = set(parts["train"]), set(parts["val"]), set(parts["test"])
    disjoint = not (tr & va) and not (tr & te) and not (va & te)
    complete = (tr | va | te) == set(all_episodes)
    return bool(disjoint), bool(complete)


QUIZ_SPLITS = {"q1": "A", "q2": "C", "q3": "A", "q4": "D", "q5": "C", "q6": "D", "q7": "B", "q8": "C"}
