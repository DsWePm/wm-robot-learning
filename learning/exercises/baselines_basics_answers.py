"""baselines_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py --file ~/Job/learning/exercises/baselines_basics_answers.py
"""
import numpy as np


def b01_transition_rows(lengths):
    """参考实现：多个 episode 的行首尾相接放在一张表里，lengths 是每个 episode 的长度（按表里的顺序）。
    返回整数数组：所有"下一行 t+1 仍在同一个 episode 里"的行 t 的行号，从小到大。"""
    lengths = [int(L) for L in lengths]
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int) if lengths else np.zeros(0, dtype=int)
    parts = [s + np.arange(L - 1) for s, L in zip(starts, lengths) if L > 1]       # 每个 episode 只贡献前 L-1 行
    return np.concatenate(parts).astype(int) if parts else np.zeros(0, dtype=int)


def b02_standardize_with_train(train, other, eps=1e-6):
    """参考实现：train、other 都是形状 (n, D) 的数组（other 比如是验证集）。
    返回 (train_std, other_std)：两者都用"train 的"逐列均值和标准差做 (x - 均值) / (标准差 + eps)。不要改动输入。"""
    mean, std = train.mean(axis=0), train.std(axis=0)                              # 统计量只来自 train
    return (train - mean) / (std + eps), (other - mean) / (std + eps)              # 同一套统计量套到两份数据上


def b03_unstandardize(y, mean, std, eps=1e-6):
    """参考实现：已知 y = (x - mean) / (std + eps)，求回 x。"""
    return y * (std + eps) + mean                                                  # 与标准化严格互逆（别漏 eps）


def b04_group_folds(episode, k, seed):
    """参考实现：episode 是长度 n 的整数数组，第 i 个元素是第 i 行所属的 episode 编号（编号不一定从 0 连续）。
    返回长度 n 的整数数组 fold：每一行属于哪一折（0..k-1）。要求：
      - 同一个 episode 的所有行必须在同一折里；
      - 各折包含的 episode 个数相差不超过 1；
      - 先把 episode 编号用 np.random.default_rng(seed) 打乱再分配，所以换一个 seed 通常会得到不同的分法，同一个 seed 结果相同。"""
    episode = np.asarray(episode)
    ids = np.unique(episode)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)                                                               # 先打乱，避免编号顺序带来的偏差
    fold_of = {int(e): i % k for i, e in enumerate(ids)}                           # 第 i 个 episode 进第 i % k 折，保证各折个数相差 ≤ 1
    return np.array([fold_of[int(e)] for e in episode])                            # 同一 episode 的所有行折号相同


def b05_delta_target(cur, nxt):
    """参考实现：返回 nxt - cur（形状不变，不改动输入）。"""
    return nxt - cur


def b06_predict_next(cur, delta_hat):
    """参考实现：返回预测的下一步 = cur + delta_hat（新数组，不改动输入）。"""
    return cur + delta_hat


def b07_mse_per_dim_sigma(pred, true, train_std, eps=1e-6):
    """参考实现：pred、true 形状 (n, D)，train_std 形状 (D,)（训练集里每一维自己的标准差）。
    返回形状 (D,) 的数组：第 d 维 = 在 n 行上取平均 ((pred - true)[:, d] / (train_std[d] + eps)) ** 2。"""
    return (((pred - true) / (train_std + eps)) ** 2).mean(axis=0)                 # 先除以 σ、再平方、再沿着"行"取平均


def b08_ratio_of_means(err_method, err_copy):
    """参考实现：err_method、err_copy 是两个方法在各维上的 MSE（形状 (D,)）。
    返回 Python 浮点数 err_method.mean() / err_copy.mean()，即"总误差之比"（< 1 表示比复制好）。"""
    return float(np.mean(err_method) / np.mean(err_copy))                          # 先各自取平均，再相除


def b09_ridge_fit(X, Y, lam):
    """参考实现：X 形状 (n, p)，Y 形状 (n, q)，lam ≥ 0 是正则强度。
    返回字典 {"W": (p, q), "xm": (p,), "ym": (q,)}："""
    xm, ym = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - xm, Y - ym                                                        # 居中：截距由均值给出，不被 lam 惩罚
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)         # 解线性方程，比先求逆再乘更稳
    return {"W": W, "xm": xm, "ym": ym}


def b10_ridge_predict(model, X):
    """参考实现：model 是 b09_ridge_fit 返回的字典。返回 (X - xm) @ W + ym，形状 (n, q)。"""
    return (X - model["xm"]) @ model["W"] + model["ym"]                            # 用训练时的 xm，不是 X 自己的均值


def b11_cv_pick_lambda(X, Y, episode, lams, k=5, seed=7):
    """参考实现：用"按 episode 分组"的 K 折交叉验证，从候选 lams（列表）里选出 λ。
    对每个候选 λ：每一折留出一部分 episode 当考试，用其余的拟合（请调用你自己的 b09_ridge_fit），
    在留出的行上预测（b10_ridge_predict），算 平均平方误差 np.mean((预测 - Y) ** 2)。
    把 k 折的误差汇总成一个数（所有留出行的平方误差之和 ÷ 总行数），返回平均误差最小的那个 λ（取自 lams 的原值）。"""
    fold = b04_group_folds(episode, k, seed)
    totals = {}
    for lam in lams:
        sse = 0.0
        for f in range(k):
            tr, ho = fold != f, fold == f
            if not ho.any():
                continue
            model = b09_ridge_fit(X[tr], Y[tr], lam)
            sse += float(((b10_ridge_predict(model, X[ho]) - Y[ho]) ** 2).sum())    # 留出行的平方误差之和
        totals[lam] = sse / X.shape[0]
    return min(totals, key=totals.get)


def b12_bootstrap_ratio(err_method, err_ref, episode, n_boot=2000, seed=7):
    """参考实现：err_method、err_ref 是长度 n 的数组：每个转移上两个方法的误差；episode 是每行所属的 episode 编号。
    目标量：比值 r = 误差总和(method) / 误差总和(ref)。返回 (下限, 上限)，即 n_boot 次重抽样得到的 r 的 2.5% 和 97.5% 分位数（浮点数）。"""
    _, inv = np.unique(episode, return_inverse=True)
    s_m, s_r = np.bincount(inv, weights=err_method), np.bincount(inv, weights=err_ref)    # 每个 episode 的误差总和
    pick = np.random.default_rng(seed).integers(0, len(s_m), size=(n_boot, len(s_m)))     # 整条 episode 有放回地抽
    r = s_m[pick].sum(axis=1) / s_r[pick].sum(axis=1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return float(lo), float(hi)


QUIZ_PITFALLS = {"q1": "B", "q2": "D", "q3": "A", "q4": "C", "q5": "B",
                 "q6": "A", "q7": "D", "q8": "C", "q9": "A", "q10": "D"}


def b14_mini_pipeline(cur_tr, a_tr, nxt_tr, cur_va, a_va, nxt_va, lam):
    """参考实现：cur_*：(n, D) 当前状态；a_*：(n, A) 动作；nxt_*：(n, D) 真实的下一步状态；_tr 是训练、_va 是验证。
    返回字典 {"copy": 复制基线的平均误差, "ridge": 线性残差回归的平均误差, "ratio": ridge/copy}，都是 Python 浮点数。步骤（请调用你前面写的函数）："""
    cur_tr_s, cur_va_s = b02_standardize_with_train(cur_tr, cur_va)
    a_tr_s, a_va_s = b02_standardize_with_train(a_tr, a_va)
    X_tr, X_va = np.concatenate([cur_tr_s, a_tr_s], axis=1), np.concatenate([cur_va_s, a_va_s], axis=1)
    d_tr = b05_delta_target(cur_tr, nxt_tr)
    d_mean, d_std = d_tr.mean(axis=0), d_tr.std(axis=0)                            # 变化量的统计量也只来自训练集
    Y_tr = (d_tr - d_mean) / (d_std + 1e-6)
    model = b09_ridge_fit(X_tr, Y_tr, lam)
    delta_hat = b03_unstandardize(b10_ridge_predict(model, X_va), d_mean, d_std)  # 还原回原单位
    next_hat = b06_predict_next(cur_va, delta_hat)
    sigma = np.std(cur_tr, axis=0)                                                 # 误差单位：训练集里 cur 每一维自己的标准差
    e_copy = b07_mse_per_dim_sigma(cur_va, nxt_va, sigma)
    e_ridge = b07_mse_per_dim_sigma(next_hat, nxt_va, sigma)
    return {"copy": float(e_copy.mean()), "ridge": float(e_ridge.mean()), "ratio": b08_ratio_of_means(e_ridge, e_copy)}
