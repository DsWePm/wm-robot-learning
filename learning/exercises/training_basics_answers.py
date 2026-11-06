"""training_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_training_basics.py --file ~/Job/learning/exercises/training_basics_answers.py
"""
import math

import numpy as np


def t01_select_best(val_by_step):
    finite = {s: l for s, l in val_by_step.items() if math.isfinite(l)}      # NaN 不参与比较
    if not finite:
        return None
    best = min(finite.values())
    return min(s for s, l in finite.items() if l == best)                    # 并列取步数最小的


def t02_is_best_flags(losses):
    best, flags = float("inf"), []
    for l in losses:
        ok = math.isfinite(l) and l < best                                   # 严格小于历史最小值；NaN 永远不是
        flags.append(int(ok))
        if ok:
            best = l
    return flags


def t03_early_stop_step(val_losses, patience):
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
    return int(math.ceil(n_samples / batch_size)), float(updates * batch_size / n_samples)     # 向上取整，不能用 //


def t05_throughput(n_updates, batch_size, train_seconds):
    return {"sec_per_update": float(train_seconds / n_updates), "samples_per_sec": float(n_updates * batch_size / train_seconds)}


def t06_baseline_loss(Y_val, grip_train_mean, grip_weight=1.0):
    cont = float((Y_val[:, :6] ** 2).mean())                                 # 连续维预测 0（训练均值）
    grip = float(((Y_val[:, 6] - grip_train_mean) ** 2).mean())              # 夹爪预测训练集的均值，不是验证集的
    return cont + grip_weight * grip


def t07_skill_score(model_loss, baseline_loss):
    return float(1 - model_loss / baseline_loss)


def t08_stopped_by(elapsed_seconds, updates_done, max_updates, max_minutes):
    if updates_done >= max_updates:
        return "max_updates"
    if elapsed_seconds >= max_minutes * 60:                                  # 分钟换算成秒
        return "max_minutes"
    return None


QUIZ_TRAINING = {"q1": "C", "q2": "B", "q3": "D", "q4": "A", "q5": "C", "q6": "B", "q7": "A", "q8": "D"}
