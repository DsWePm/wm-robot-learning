"""overfit_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_overfit_basics.py --file ~/Job/learning/exercises/overfit_basics_answers.py
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def o01_first_step_below(losses, frac):
    """参考实现：losses 是每一步的损失列表（第 1 个元素是第 1 步）。
    返回第一个满足 losses[i] < frac * losses[0] 的"步数"（从 1 开始数，Python int）；从没满足就返回 None。"""
    thr = frac * losses[0]
    for i, l in enumerate(losses):
        if l < thr:                                         # 严格小于
            return i + 1                                    # 步数从 1 开始数
    return None


def o02_loss_curve_ok(losses, drop_ratio=0.05):
    """参考实现：losses 是每一步的损失列表。返回 True 当且仅当：
    ① 所有损失都是有限数（没有 NaN、没有 ±inf——**中间任何一步**出现都算不合格）；② 最后一步的损失 < drop_ratio × 第一步的损失。"""
    a = np.asarray(losses, dtype=float)
    return bool(np.isfinite(a).all() and a[-1] < drop_ratio * a[0])      # 先查有限性（任何一步），再比较首尾


def o03_sign_accuracy(pred, true):
    """参考实现：pred、true 是长度 n 的一维数组；true 里只有 -1 和 +1。
    返回 Python 浮点数：np.sign(pred) 与 true 相等的比例。预测值恰好等于 0 时 np.sign 是 0，不等于 ±1，算错。"""
    return float((np.sign(pred) == true).mean())            # 比较符号，不比较数值


def o04_clip_report(pred_raw, lo, hi):
    """参考实现：pred_raw 形状 (n, D)（还没有裁剪的预测）。返回字典：
        {"frac_outside": 形状 (D,)，每一维"超出 [lo, hi] 的样本所占比例"（严格超出：< lo 或 > hi）,
         "max_change":  形状 (D,)，每一维"裁剪造成的最大改动" max |pred - clip(pred, lo, hi)|}
    背景：裁剪（clamp）会悄悄改动预测；报告里要说清楚改了多少、改在哪一维。
    例子：某一维 [1.04, 0.5, -1.2]，范围 [-1, 1] → 超出比例 2/3，最大改动 0.2。
    陷阱：只检查上界、忘了下界；比例是对样本（axis=0）取平均，不是对维度。"""
    clipped = np.clip(pred_raw, lo, hi)
    return {"frac_outside": ((pred_raw < lo) | (pred_raw > hi)).mean(axis=0),        # 上下界都要查；对样本取平均
            "max_change": np.abs(pred_raw - clipped).max(axis=0)}


def o05_mae_over_std(pred, true):
    """参考实现：pred、true 形状 (n, D)。返回形状 (D,)：每一维 平均绝对误差 ÷ true 在这一维的标准差（np.std，ddof=0）。"""
    return np.abs(pred - true).mean(axis=0) / true.std(axis=0)             # 除以真实动作自己的标准差


def o06_shift_labels(Y, episode):
    """参考实现：Y 形状 (n, D) 是每一行的标签；episode 形状 (n,)，同一个 episode 的行是连续的一段。
    返回新数组：每一行的标签换成"下一行的标签"，但**只有下一行属于同一个 episode 时才换**；每个 episode 的最后一行保持不变。不改动输入。"""
    out = Y.copy()
    same = episode[1:] == episode[:-1]                       # 下一行与本行同属一个 episode 才换
    out[:-1][same] = Y[1:][same]
    return out


def o07_select_rows(episode, chosen):
    """参考实现：episode 是长度 n 的整数数组（每一行属于哪个 episode），chosen 是选定的 episode 编号列表。
    返回整数数组：所有 episode 属于 chosen 的行的下标，**保持原来的顺序**（从小到大），不打乱、不按 chosen 的顺序重排。"""
    return np.where(np.isin(episode, chosen))[0]             # 保持原始顺序


def o08_can_overfit(make_model, X, Y, steps, lr, seed):
    """参考实现：这是过拟合测试本身。要求：
      1. torch.manual_seed(seed)，然后 model = make_model()（先设种子再建模型，初始化才可复现）；
      2. 用 torch.optim.Adam(model.parameters(), lr)，在**同一个** batch (X, Y) 上做 steps 次更新，每次的损失是 F.mse_loss(model(X), Y)；
         每次更新的顺序：zero_grad → 前向算损失 → backward → step；
      3. 返回 (first_loss, last_loss)：第 1 次更新**前**算出的损失，和第 steps 次更新**前**算出的损失（都是 Python 浮点数）。
    不要改动 X、Y。
    背景：一个正确的训练流程应该能把很小的数据拟合得很好。降不下去，说明数据、标签、模型容量、学习率或梯度有问题。
    提示：每一步先算损失 loss（这就是"更新前"的损失），记录它，再 backward 和 step。"""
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
