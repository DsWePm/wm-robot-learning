"""baselines_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py --file ~/Job/learning/exercises/baselines_basics_answers.py
"""
import numpy as np


def b01_transition_rows(lengths):
    lengths = [int(L) for L in lengths]
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(int) if lengths else np.zeros(0, dtype=int)
    parts = [s + np.arange(L - 1) for s, L in zip(starts, lengths) if L > 1]       # 每个 episode 只贡献前 L-1 行
    return np.concatenate(parts).astype(int) if parts else np.zeros(0, dtype=int)


def b02_standardize_with_train(train, other, eps=1e-6):
    mean, std = train.mean(axis=0), train.std(axis=0)                              # 统计量只来自 train
    return (train - mean) / (std + eps), (other - mean) / (std + eps)              # 同一套统计量套到两份数据上


def b03_unstandardize(y, mean, std, eps=1e-6):
    return y * (std + eps) + mean                                                  # 与标准化严格互逆（别漏 eps）


def b04_group_folds(episode, k, seed):
    episode = np.asarray(episode)
    ids = np.unique(episode)
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)                                                               # 先打乱，避免编号顺序带来的偏差
    fold_of = {int(e): i % k for i, e in enumerate(ids)}                           # 第 i 个 episode 进第 i % k 折，保证各折个数相差 ≤ 1
    return np.array([fold_of[int(e)] for e in episode])                            # 同一 episode 的所有行折号相同


def b05_delta_target(cur, nxt):
    return nxt - cur


def b06_predict_next(cur, delta_hat):
    return cur + delta_hat


def b07_mse_per_dim_sigma(pred, true, train_std, eps=1e-6):
    return (((pred - true) / (train_std + eps)) ** 2).mean(axis=0)                 # 先除以 σ、再平方、再沿着"行"取平均


def b08_ratio_of_means(err_method, err_copy):
    return float(np.mean(err_method) / np.mean(err_copy))                          # 先各自取平均，再相除


def b09_ridge_fit(X, Y, lam):
    xm, ym = X.mean(axis=0), Y.mean(axis=0)
    Xc, Yc = X - xm, Y - ym                                                        # 居中：截距由均值给出，不被 lam 惩罚
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)         # 解线性方程，比先求逆再乘更稳
    return {"W": W, "xm": xm, "ym": ym}


def b10_ridge_predict(model, X):
    return (X - model["xm"]) @ model["W"] + model["ym"]                            # 用训练时的 xm，不是 X 自己的均值


def b11_cv_pick_lambda(X, Y, episode, lams, k=5, seed=7):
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
    _, inv = np.unique(episode, return_inverse=True)
    s_m, s_r = np.bincount(inv, weights=err_method), np.bincount(inv, weights=err_ref)    # 每个 episode 的误差总和
    pick = np.random.default_rng(seed).integers(0, len(s_m), size=(n_boot, len(s_m)))     # 整条 episode 有放回地抽
    r = s_m[pick].sum(axis=1) / s_r[pick].sum(axis=1)
    lo, hi = np.percentile(r, [2.5, 97.5])
    return float(lo), float(hi)


QUIZ_PITFALLS = {"q1": "B", "q2": "D", "q3": "A", "q4": "C", "q5": "B",
                 "q6": "A", "q7": "D", "q8": "C", "q9": "A", "q10": "D"}


def b14_mini_pipeline(cur_tr, a_tr, nxt_tr, cur_va, a_va, nxt_va, lam):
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
