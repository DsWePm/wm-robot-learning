"""training_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_training_basics.py --file ~/Job/learning/exercises/training_basics_answers.py
"""
import math

import numpy as np


def t01_select_best(val_by_step):
    """参考实现：val_by_step 是字典 {评估的步数: 验证损失}（损失可能是 NaN）。
    返回验证损失最小的那个**步数**；如果有并列，取步数最小的；NaN 不参与比较；没有任何有限的损失就返回 None。"""
    finite = {s: l for s, l in val_by_step.items() if math.isfinite(l)}      # NaN 不参与比较
    if not finite:
        return None
    best = min(finite.values())
    return min(s for s, l in finite.items() if l == best)                    # 并列取步数最小的


def t02_is_best_flags(losses):
    """参考实现：losses 是按评估先后排列的验证损失列表。返回等长的 0/1 列表：第 i 个为 1 当且仅当
    losses[i] **严格小于**之前所有（有限的）损失，第一个有限的损失算 1；NaN 永远是 0；与历史最小值相等不算（0）。"""
    best, flags = float("inf"), []
    for l in losses:
        ok = math.isfinite(l) and l < best                                   # 严格小于历史最小值；NaN 永远不是
        flags.append(int(ok))
        if ok:
            best = l
    return flags


def t03_early_stop_step(val_losses, patience):
    """参考实现：val_losses 是按评估先后排列的验证损失列表。早停规则：在某次评估之后，如果**连续 patience 次**评估
    都没有严格刷新历史最小值，就在第 patience 次未改善的那次评估时停止。返回触发停止时的评估序号（从 1 开始数）；从未触发返回 None。"""
    best, bad = float("inf"), 0
    for i, l in enumerate(val_losses, start=1):
        if math.isfinite(l) and l < best:
            best, bad = l, 0                                                 # 刷新了就清零
        else:
            bad += 1
            if bad >= patience:
                return i
    return None


def t04_epochs_covered(updates, batch_size, n_samples):
    """参考实现：返回 (updates_per_epoch, epochs)：
        updates_per_epoch = 走完一遍全部样本需要多少次更新（不丢最后一个不满的 batch，所以是向上取整），Python int；
        epochs            = updates 次更新一共"看了"多少遍训练集 = updates × batch_size ÷ n_samples，Python 浮点数。
    例子：updates=500, batch_size=256, n_samples=6758 → (27, 18.94…)：6758/256 = 26.4，向上取整 27；500×256/6758 ≈ 18.94。
    陷阱：用整除 // 会把 26.4 变成 26，少算一次。"""
    return int(math.ceil(n_samples / batch_size)), float(updates * batch_size / n_samples)     # 向上取整，不能用 //


def t05_throughput(n_updates, batch_size, train_seconds):
    """参考实现：返回字典 {"sec_per_update": 每次更新的秒数, "samples_per_sec": 每秒处理的样本数}，都是 Python 浮点数。
    train_seconds 是只算训练步的耗时。
    例子：n_updates=500, batch_size=256, train_seconds=2.35 → sec_per_update=0.0047，samples_per_sec≈54468。
    背景：吞吐用来安排后台训练的预算。如果拿"含读数据和评估的总耗时"来算，吞吐会被低估。"""
    return {"sec_per_update": float(train_seconds / n_updates), "samples_per_sec": float(n_updates * batch_size / train_seconds)}


def t06_baseline_loss(Y_val, grip_train_mean, grip_weight=1.0):
    """参考实现：Y_val 形状 (n, 7)：验证集的标准化标签（前 6 维是连续量，已用训练统计量标准化；第 7 维是夹爪）。
    参照模型：连续 6 维一律预测 0（标准化后训练均值就是 0），夹爪一律预测 grip_train_mean（训练集夹爪标签的均值）。
    返回它在验证集上的总损失（Python 浮点数）：
        cont = mean(Y_val[:, :6] ** 2)，grip = mean((Y_val[:, 6] - grip_train_mean) ** 2)，total = cont + grip_weight * grip。
    背景：它代表"什么都没学"的水平；模型的验证损失要和它比才有意义。
    陷阱：不能用验证集自己的均值做预测（那是偷看验证集，会让参照变得太好）。"""
    cont = float((Y_val[:, :6] ** 2).mean())                                 # 连续维预测 0（训练均值）
    grip = float(((Y_val[:, 6] - grip_train_mean) ** 2).mean())              # 夹爪预测训练集的均值，不是验证集的
    return cont + grip_weight * grip


def t07_skill_score(model_loss, baseline_loss):
    """参考实现：返回 1 - model_loss / baseline_loss（Python 浮点数）：正数表示比基线好、数值就是降低的比例；0 表示持平；负数表示比基线还差。
    例子：model=0.8118, baseline=2.0235 → 0.5988（降低约 60%）；model=3.0, baseline=2.0 → -0.5。
    陷阱：写成 baseline/model 或 (baseline - model)/model。"""
    return float(1 - model_loss / baseline_loss)


def t08_stopped_by(elapsed_seconds, updates_done, max_updates, max_minutes):
    """参考实现：训练有两个上限：更新次数和时间。返回字符串：
        "max_updates"：updates_done >= max_updates（更新次数先到，或两者同时到）；
        "max_minutes"：否则，如果 elapsed_seconds >= max_minutes × 60；
        None：两个上限都没到（还可以继续）。
    例子：(10, 500, 500, 20) → "max_updates"；(1300, 100, 500, 20) → "max_minutes"；(100, 100, 500, 20) → None；(1200, 100, 500, 20) → "max_minutes"。
    陷阱：时间上限的单位是分钟，elapsed 的单位是秒，要换算。"""
    if updates_done >= max_updates:
        return "max_updates"
    if elapsed_seconds >= max_minutes * 60:                                  # 分钟换算成秒
        return "max_minutes"
    return None


QUIZ_TRAINING = {"q1": "C", "q2": "B", "q3": "D", "q4": "A", "q5": "C", "q6": "B", "q7": "A", "q8": "D"}
