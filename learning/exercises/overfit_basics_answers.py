"""overfit_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_overfit_basics.py --file ~/Job/learning/exercises/overfit_basics_answers.py
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def o01_first_step_below(losses, frac):
    thr = frac * losses[0]
    for i, l in enumerate(losses):
        if l < thr:                                         # 严格小于
            return i + 1                                    # 步数从 1 开始数
    return None


def o02_loss_curve_ok(losses, drop_ratio=0.05):
    a = np.asarray(losses, dtype=float)
    return bool(np.isfinite(a).all() and a[-1] < drop_ratio * a[0])      # 先查有限性（任何一步），再比较首尾


def o03_sign_accuracy(pred, true):
    return float((np.sign(pred) == true).mean())            # 比较符号，不比较数值


def o04_clip_report(pred_raw, lo, hi):
    clipped = np.clip(pred_raw, lo, hi)
    return {"frac_outside": ((pred_raw < lo) | (pred_raw > hi)).mean(axis=0),        # 上下界都要查；对样本取平均
            "max_change": np.abs(pred_raw - clipped).max(axis=0)}


def o05_mae_over_std(pred, true):
    return np.abs(pred - true).mean(axis=0) / true.std(axis=0)             # 除以真实动作自己的标准差


def o06_shift_labels(Y, episode):
    out = Y.copy()
    same = episode[1:] == episode[:-1]                       # 下一行与本行同属一个 episode 才换
    out[:-1][same] = Y[1:][same]
    return out


def o07_select_rows(episode, chosen):
    return np.where(np.isin(episode, chosen))[0]             # 保持原始顺序


def o08_can_overfit(make_model, X, Y, steps, lr, seed):
    torch.manual_seed(seed)                                  # 先设种子再建模型
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr)
    first = last = None
    for i in range(steps):
        loss = F.mse_loss(model(X), Y)                       # 这是"更新前"的损失
        if i == 0:
            first = float(loss.detach())
        if i == steps - 1:
            last = float(loss.detach())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return first, last


QUIZ_OVERFIT = {"q1": "B", "q2": "D", "q3": "A", "q4": "C", "q5": "B", "q6": "A", "q7": "C", "q8": "D"}
