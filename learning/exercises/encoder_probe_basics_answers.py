"""encoder_probe_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。"""
import numpy as np


def p01_ridge_probe(Xtr, Ytr, Xte, lam):
    xm, ym = Xtr.mean(0), Ytr.mean(0)                     # 统计量只用训练集
    A, B = Xtr - xm, Ytr - ym                             # 中心化后截距就“消失”了，不会被惩罚
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)
    return (Xte - xm) @ W + ym                            # 测试集减训练集的均值；lam 很大时 W→0，预测→训练集 y 的均值


def p02_planar_error_cm(pred, true):
    d = np.asarray(pred, float)[:, :2] - np.asarray(true, float)[:, :2]   # 只看 x、y
    return np.linalg.norm(d, axis=1) * 100                               # 每行一个距离，米 → 厘米


def p03_per_channel_stats(F):
    F = np.asarray(F, float)
    return F.mean(axis=(0, 2, 3)), F.std(axis=(0, 2, 3))                 # 样本和格子都平均掉，只留通道


def p04_count_near_constant(Ftr, thr=1e-3):
    return int((np.asarray(Ftr, float).std(axis=0) < thr).sum())          # 沿样本方向；和阈值比较；转成 Python int


def p05_conv1x1(x, W, b):
    return np.einsum("kc,nchw->nkhw", W, x) + b[None, :, None, None]     # 每个格子共享同一个 W；偏置加在 K 维


def p06_train_vram_mb(n_params, optimizer="adam", bytes_per=4):
    states = {"adam": 2, "adamw": 2, "sgd_momentum": 1, "sgd": 0}
    if optimizer not in states:
        raise ValueError(f"不认识的优化器 {optimizer!r}")
    return float(n_params * bytes_per * (2 + states[optimizer]) / 1e6)   # 权重 + 梯度 + 状态


def p07_param_groups(named, backbone_prefix="layer4.", head_lr=3e-4, backbone_ratio=0.1):
    head = [n for n, trainable in named if trainable and not n.startswith(backbone_prefix)]
    back = [n for n, trainable in named if trainable and n.startswith(backbone_prefix)]
    return [{"names": head, "lr": head_lr}, {"names": back, "lr": head_lr * backbone_ratio}]


QUIZ_PROBE = {"q1": "C", "q2": "A", "q3": "C", "q4": "D", "q5": "D", "q6": "A",
              "q7": "C", "q8": "B", "q9": "C", "q10": "B", "q11": "D", "q12": "A"}
