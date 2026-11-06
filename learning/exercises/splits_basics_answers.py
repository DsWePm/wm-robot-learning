"""splits_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_splits_basics.py --file ~/Job/learning/exercises/splits_basics_answers.py
"""
import numpy as np


def s01_split_by_episode(episodes, seed, val_frac=0.15, test_frac=0.15):
    rng = np.random.default_rng(seed)
    eps = np.array(sorted(int(e) for e in episodes))        # 先排序：输入顺序不同，结果也一样
    rng.shuffle(eps)
    n = len(eps)
    n_val, n_test = max(1, round(val_frac * n)), max(1, round(test_frac * n))
    return {"test": sorted(int(e) for e in eps[:n_test]),                       # 先取测试，再取验证，其余训练
            "val": sorted(int(e) for e in eps[n_test:n_test + n_val]),
            "train": sorted(int(e) for e in eps[n_test + n_val:])}


def s02_window_ok(episode, start, H):
    episode = np.asarray(episode)
    if start < 0 or start + H >= len(episode):                                      # 先排除负下标和越界
        return False
    return bool(episode[start] == episode[start + H])                               # 首尾同属一个 episode，中间也一定同属


def s03_n_windows(lengths, H):
    return int(sum(max(0, int(L) - H) for L in lengths))                            # L <= H 的 episode 按 0 算


def s04_train_only_stats(x, episode, train_eps):
    mask = np.isin(episode, train_eps)                                              # 只取训练 episode 的行
    return x[mask].mean(axis=0), x[mask].std(axis=0)


def s05_zero_variance_dims(x, tol=1e-12):
    return [int(i) for i in np.where(x.std(axis=0) < tol)[0]]                       # 用阈值，不用 == 0


def s06_within_episode_deltas(state, episode):
    same = episode[1:] == episode[:-1]                                              # 相邻两行属于同一个 episode 才算
    return (state[1:] - state[:-1])[same]


def s07_partition_checks(parts, all_episodes):
    tr, va, te = set(parts["train"]), set(parts["val"]), set(parts["test"])
    disjoint = not (tr & va) and not (tr & te) and not (va & te)
    complete = (tr | va | te) == set(all_episodes)
    return bool(disjoint), bool(complete)


QUIZ_SPLITS = {"q1": "A", "q2": "C", "q3": "A", "q4": "D", "q5": "C", "q6": "D", "q7": "B", "q8": "C"}
