"""encoder_probe_basics.py 的参考答案。先自己做，做不出再看。每题的注释写了为什么这样写。"""
import numpy as np


def p01_ridge_probe(Xtr, Ytr, Xte, lam):
    """参考实现：Xtr (n, d) 训练特征，Ytr (n, k) 训练标签（例如碗的 xyz），Xte (m, d) 测试特征，lam > 0。
    返回 (m, k) 的预测。要求：
      · 截距**不惩罚**：先用**训练集**的均值把 X 和 Y 都中心化（xm = Xtr.mean(0)，ym = Ytr.mean(0)），
        在中心化后的数据上解 W = (AᵀA + lam·I)⁻¹ AᵀB，预测 = (Xte − xm) @ W + ym；
      · 测试集用的是**训练集**的均值 xm，不能用 Xte 自己的均值；
      · 用 np.linalg.solve，不要用 np.linalg.inv（数值更稳）。
    陷阱：① 把截距也放进惩罚（例如在 X 后面拼一列 1 一起解）→ lam 大时预测被拉向 0 而不是拉向均值；
          ② 用测试集统计量中心化（偷看测试集）。
    例子：Xtr=[[0],[1],[2]]，Ytr=[[1],[3],[5]]（y=2x+1），lam 很小时，Xte=[[3]] → 约 [[7]]；lam 很大时 → 约 [[3]]（训练集 y 的均值）。"""
    xm, ym = Xtr.mean(0), Ytr.mean(0)                     # 统计量只用训练集
    A, B = Xtr - xm, Ytr - ym                             # 中心化后截距就“消失”了，不会被惩罚
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)
    return (Xte - xm) @ W + ym                            # 测试集减训练集的均值；lam 很大时 W→0，预测→训练集 y 的均值


def p02_planar_error_cm(pred, true):
    """参考实现：pred、true 形状 (n, 3)，单位米，顺序 x, y, z。返回形状 (n,) 的数组：每个样本在**水平面**（只看 x、y）上的
    欧氏距离，单位**厘米**。
    背景：任务成功看的是碗和盘子的水平距离；高度几乎不变，混进来会让数字看起来更好或更坏。
    例子：pred=[[0.03,0.04,0.9]]，true=[[0,0,0.8]] → [5.0]（3-4-5 三角形，z 的 10 cm 差不算）。
    陷阱：把 z 也算进去、忘了乘 100、对整个数组求一个范数而不是每行一个。"""
    d = np.asarray(pred, float)[:, :2] - np.asarray(true, float)[:, :2]   # 只看 x、y
    return np.linalg.norm(d, axis=1) * 100                               # 每行一个距离，米 → 厘米


def p03_per_channel_stats(F):
    """参考实现：F 形状 (N, C, H, W)：N 个样本、C 个通道、H×W 个格子。返回 (mean, std) 两个形状都是 (C,) 的数组：
    每个通道在**所有样本和所有格子**上的均值与（总体）标准差。
    背景：spatial-bc 里按每一维（C×H×W 个数各自统计）标准化出了事；按通道统计时同一通道的 H×W 个格子共享一组统计量，
          就像 BatchNorm 那样，不会出现“分母≈0”的维度（除非整个通道都是常数）。
    提示：沿 axis=(0, 2, 3) 求。
    陷阱：沿 axis=0 求会得到 (C, H, W)；沿 axis=1 求是在通道之间平均，含义完全不同。"""
    F = np.asarray(F, float)
    return F.mean(axis=(0, 2, 3)), F.std(axis=(0, 2, 3))                 # 样本和格子都平均掉，只留通道


def p04_count_near_constant(Ftr, thr=1e-3):
    """参考实现：Ftr 形状 (n, d) 的训练特征。返回 Python int：训练集上标准差小于 thr 的维度个数。
    背景：按每一维标准化时这些维度的分母≈0，验证集只要有一点点不同就被放大成巨大的数——spatial-bc 第一次运行时
          8192 维里有 195 维小于 1e-3，验证损失爆到几千；池化 512 维里一维都没有。标准化之前先跑这个检查。
    陷阱：沿 axis=1 求（每个样本一个标准差）；用 == 0 判断（整列 0.1 的标准差是 1e-17 不是 0）；返回 numpy 整数而不是 int。"""
    return int((np.asarray(Ftr, float).std(axis=0) < thr).sum())          # 沿样本方向；和阈值比较；转成 Python int


def p05_conv1x1(x, W, b):
    """参考实现：x 形状 (N, C, H, W)，W 形状 (K, C)，b 形状 (K,)。返回 (N, K, H, W)：
        out[n, k, i, j] = Σ_c W[k, c] · x[n, c, i, j] + b[k]
    也就是说：**每个格子 (i, j) 用同一个线性层**把 C 维向量变成 K 维。这就是 spatial-bc 里 conv1x1 头做的事，
    它的参数只有 K×C + K 个，与格子数无关；而把 C×H×W 展平接全连接层，参数要多 H×W 倍。
    提示：np.einsum("kc,nchw->nkhw", W, x) 再加 b[None, :, None, None]。
    陷阱：偏置广播到错的维度（b 必须加在 K 那一维上）；把 W 转置了。"""
    return np.einsum("kc,nchw->nkhw", W, x) + b[None, :, None, None]     # 每个格子共享同一个 W；偏置加在 K 维


def p06_train_vram_mb(n_params, optimizer="adam", bytes_per=4):
    """参考实现：返回 Python 浮点数，单位 MB（1 MB = 1e6 字节）：
        权重 1 份 + 梯度 1 份 + 优化器状态（adam/adamw：2 份动量；sgd_momentum：1 份；sgd：0 份），每份 n_params × bytes_per 字节。
    例子：ResNet18 约 11.7e6 个参数、adam、float32 → 11.7e6 × 4 × 4 / 1e6 = 187.2 MB。
    背景：真正占显存大头的往往是激活值（与批大小、分辨率成正比），这里不算；推理时（no_grad）只需要权重。
    陷阱：忘了梯度那一份；adam 只算 1 份状态；把 MB 按 2**20 算（本题统一用 1e6）。
    对不认识的 optimizer 名字抛出 ValueError。"""
    states = {"adam": 2, "adamw": 2, "sgd_momentum": 1, "sgd": 0}
    if optimizer not in states:
        raise ValueError(f"不认识的优化器 {optimizer!r}")
    return float(n_params * bytes_per * (2 + states[optimizer]) / 1e6)   # 权重 + 梯度 + 状态


def p07_param_groups(named, backbone_prefix="layer4.", head_lr=3e-4, backbone_ratio=0.1):
    """参考实现：named 是 [(参数名, 是否可训练), ...] 的列表，例如
        [("layer4.0.conv1.weight", True), ("reduce.weight", True), ("mlp.net.0.weight", True), ("stem.weight", False)]
    返回两个字典组成的列表（顺序固定：头在前，主干在后）：
        [{"names": [头的参数名...], "lr": head_lr},
         {"names": [主干的参数名...], "lr": head_lr * backbone_ratio}]
    规则：名字以 backbone_prefix 开头的是主干，其余是头；**不可训练的参数两组都不放**；组内保持原来的顺序。
    背景：微调时主干用小学习率，避免一开始的大梯度破坏预训练特征（finetune-layer4 里主干与头同学习率时，layer4 权重移动了
          约 19，十分之一学习率时约 3）。真实代码里放的是参数张量，这里用名字方便检查。
    陷阱：用 `backbone_prefix in name` 而不是 startswith（"mlp.layer4.x" 会被误判）；把冻结参数也放进去；主干学习率忘了乘比例。"""
    head = [n for n, trainable in named if trainable and not n.startswith(backbone_prefix)]
    back = [n for n, trainable in named if trainable and n.startswith(backbone_prefix)]
    return [{"names": head, "lr": head_lr}, {"names": back, "lr": head_lr * backbone_ratio}]


QUIZ_PROBE = {"q1": "C", "q2": "A", "q3": "C", "q4": "D", "q5": "D", "q6": "A",
              "q7": "C", "q8": "B", "q9": "C", "q10": "B", "q11": "D", "q12": "A"}
