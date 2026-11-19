"""wm_basics.py 的参考答案。先自己做，做完再对照。"""
import numpy as np


def g01_can_attend(q_step, q_kind, k_step, k_kind):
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
    per = n_cells + 2                                 # 画面格 + 状态 + 动作
    base = 1 + per * np.arange(n_steps)               # 第 0 位是任务 token
    img = base[:, None] + np.arange(n_cells)[None]
    return img, base + n_cells, base + n_cells + 1


def g03_intent_mask(t, n_branch_actions, point_src, branch_kind, chunk=16):
    m = np.zeros(t + n_branch_actions, dtype=bool)
    if point_src == "replay":
        m[:t] = True                                  # 前缀来自示教重放
        if branch_kind == "control":
            m[t:t + min(chunk, n_branch_actions)] = True   # 对照块 = 原示教动作
    return m


def g04_window_starts(seq_len, T, H, branch_t=None):
    lo = 0 if branch_t is None else max(0, branch_t - H)
    hi = max(lo, seq_len - T)
    return list(range(lo, hi + 1))


def g05_copy_baseline(feats, K):
    f = np.asarray(feats, dtype=float)
    if f.ndim == 1:
        f = f[:, None]
    starts = np.arange(0, len(f) - K)                 # t + K ≤ L − 1
    return np.array([np.mean((f[starts + k] - f[starts]) ** 2) for k in range(1, K + 1)])


def g06_match_accuracy(pred, true, group):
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
    samples, target = np.asarray(samples, float), np.asarray(target, float)
    m = samples.mean(0)
    single = float(((samples - target) ** 2).mean())
    mean = float(((m - target) ** 2).mean())
    spread = float(((samples - m) ** 2).mean())
    return single, mean, spread


def g10_x0_error_gain(alpha_bar):
    ab = np.asarray(alpha_bar, float)
    out = np.sqrt((1 - ab) / ab)
    return float(out) if out.ndim == 0 else out
