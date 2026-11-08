"""配套练习：物体位置探针、空间特征、按通道标准化、微调 layer4、显存估算——拆成 7 道代码小题 + 1 组选择题。

先读这几份：
  ../reports/object-probe.md、../reports/spatial-bc.md、../reports/finetune-layer4.md   （三个实验）
  notes/concept-probe-collapse-own-encoder.md        （探针怎么做、坍塌、显存估算、自己写编码器）
  notes/concept-embedding-finetune-modular-training.md（embedding 的形态、微调、模块能不能分开训练）

怎么做
  1. 从 P01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。只用 numpy，几秒钟就能跑完。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_encoder_probe_basics.py        # 检查全部
         bash scripts/run.sh python ~/Job/learning/exercises/check_encoder_probe_basics.py 1 3    # 只检查 P01、P03
  3. 实在做不出，先把提示再读一遍；还是不行再看 encoder_probe_basics_answers.py。

这些题分别在练什么
  P01  岭回归探针（截距不惩罚，统计量只用训练集）       （object-probe 的核心）
  P02  平面误差（厘米）                                  （探针的评价指标）
  P03  按通道的均值和标准差                              （spatial-bc 的修法）
  P04  数“近似常数”的维度                                （标准化之前先检查分母）
  P05  1×1 卷积 = 每个格子共享的线性层                    （空间头）
  P06  训练显存估算                                      （11M 参数为什么 8GB 跑得动）
  P07  分层学习率的参数分组                              （微调 layer4）
  P08  12 道选择题：这几轮最容易判断错的地方
"""
import numpy as np


def p01_ridge_probe(Xtr, Ytr, Xte, lam):
    """【P01 岭回归探针】Xtr (n, d) 训练特征，Ytr (n, k) 训练标签（例如碗的 xyz），Xte (m, d) 测试特征，lam > 0。
    返回 (m, k) 的预测。要求：
      · 截距**不惩罚**：先用**训练集**的均值把 X 和 Y 都中心化（xm = Xtr.mean(0)，ym = Ytr.mean(0)），
        在中心化后的数据上解 W = (AᵀA + lam·I)⁻¹ AᵀB，预测 = (Xte − xm) @ W + ym；
      · 测试集用的是**训练集**的均值 xm，不能用 Xte 自己的均值；
      · 用 np.linalg.solve，不要用 np.linalg.inv（数值更稳）。
    陷阱：① 把截距也放进惩罚（例如在 X 后面拼一列 1 一起解）→ lam 大时预测被拉向 0 而不是拉向均值；
          ② 用测试集统计量中心化（偷看测试集）。
    例子：Xtr=[[0],[1],[2]]，Ytr=[[1],[3],[5]]（y=2x+1），lam 很小时，Xte=[[3]] → 约 [[7]]；lam 很大时 → 约 [[3]]（训练集 y 的均值）。
    """
    raise NotImplementedError


def p02_planar_error_cm(pred, true):
    """【P02 平面误差】pred、true 形状 (n, 3)，单位米，顺序 x, y, z。返回形状 (n,) 的数组：每个样本在**水平面**（只看 x、y）上的
    欧氏距离，单位**厘米**。
    背景：任务成功看的是碗和盘子的水平距离；高度几乎不变，混进来会让数字看起来更好或更坏。
    例子：pred=[[0.03,0.04,0.9]]，true=[[0,0,0.8]] → [5.0]（3-4-5 三角形，z 的 10 cm 差不算）。
    陷阱：把 z 也算进去、忘了乘 100、对整个数组求一个范数而不是每行一个。
    """
    raise NotImplementedError


def p03_per_channel_stats(F):
    """【P03 按通道统计】F 形状 (N, C, H, W)：N 个样本、C 个通道、H×W 个格子。返回 (mean, std) 两个形状都是 (C,) 的数组：
    每个通道在**所有样本和所有格子**上的均值与（总体）标准差。
    背景：spatial-bc 里按每一维（C×H×W 个数各自统计）标准化出了事；按通道统计时同一通道的 H×W 个格子共享一组统计量，
          就像 BatchNorm 那样，不会出现“分母≈0”的维度（除非整个通道都是常数）。
    提示：沿 axis=(0, 2, 3) 求。
    陷阱：沿 axis=0 求会得到 (C, H, W)；沿 axis=1 求是在通道之间平均，含义完全不同。
    """
    raise NotImplementedError


def p04_count_near_constant(Ftr, thr=1e-3):
    """【P04 数“近似常数”的维度】Ftr 形状 (n, d) 的训练特征。返回 Python int：训练集上标准差小于 thr 的维度个数。
    背景：按每一维标准化时这些维度的分母≈0，验证集只要有一点点不同就被放大成巨大的数——spatial-bc 第一次运行时
          8192 维里有 195 维小于 1e-3，验证损失爆到几千；池化 512 维里一维都没有。标准化之前先跑这个检查。
    陷阱：沿 axis=1 求（每个样本一个标准差）；用 == 0 判断（整列 0.1 的标准差是 1e-17 不是 0）；返回 numpy 整数而不是 int。
    """
    raise NotImplementedError


def p05_conv1x1(x, W, b):
    """【P05 1×1 卷积】x 形状 (N, C, H, W)，W 形状 (K, C)，b 形状 (K,)。返回 (N, K, H, W)：
        out[n, k, i, j] = Σ_c W[k, c] · x[n, c, i, j] + b[k]
    也就是说：**每个格子 (i, j) 用同一个线性层**把 C 维向量变成 K 维。这就是 spatial-bc 里 conv1x1 头做的事，
    它的参数只有 K×C + K 个，与格子数无关；而把 C×H×W 展平接全连接层，参数要多 H×W 倍。
    提示：np.einsum("kc,nchw->nkhw", W, x) 再加 b[None, :, None, None]。
    陷阱：偏置广播到错的维度（b 必须加在 K 那一维上）；把 W 转置了。
    """
    raise NotImplementedError


def p06_train_vram_mb(n_params, optimizer="adam", bytes_per=4):
    """【P06 训练显存估算（不含激活值）】返回 Python 浮点数，单位 MB（1 MB = 1e6 字节）：
        权重 1 份 + 梯度 1 份 + 优化器状态（adam/adamw：2 份动量；sgd_momentum：1 份；sgd：0 份），每份 n_params × bytes_per 字节。
    例子：ResNet18 约 11.7e6 个参数、adam、float32 → 11.7e6 × 4 × 4 / 1e6 = 187.2 MB。
    背景：真正占显存大头的往往是激活值（与批大小、分辨率成正比），这里不算；推理时（no_grad）只需要权重。
    陷阱：忘了梯度那一份；adam 只算 1 份状态；把 MB 按 2**20 算（本题统一用 1e6）。
    对不认识的 optimizer 名字抛出 ValueError。
    """
    raise NotImplementedError


def p07_param_groups(named, backbone_prefix="layer4.", head_lr=3e-4, backbone_ratio=0.1):
    """【P07 分层学习率的参数分组】named 是 [(参数名, 是否可训练), ...] 的列表，例如
        [("layer4.0.conv1.weight", True), ("reduce.weight", True), ("mlp.net.0.weight", True), ("stem.weight", False)]
    返回两个字典组成的列表（顺序固定：头在前，主干在后）：
        [{"names": [头的参数名...], "lr": head_lr},
         {"names": [主干的参数名...], "lr": head_lr * backbone_ratio}]
    规则：名字以 backbone_prefix 开头的是主干，其余是头；**不可训练的参数两组都不放**；组内保持原来的顺序。
    背景：微调时主干用小学习率，避免一开始的大梯度破坏预训练特征（finetune-layer4 里主干与头同学习率时，layer4 权重移动了
          约 19，十分之一学习率时约 3）。真实代码里放的是参数张量，这里用名字方便检查。
    陷阱：用 `backbone_prefix in name` 而不是 startswith（"mlp.layer4.x" 会被误判）；把冻结参数也放进去；主干学习率忘了乘比例。
    """
    raise NotImplementedError


# 【P08 选择题】把每题的答案字母（"A"/"B"/"C"/"D"）填进 QUIZ_PROBE。
#
# q1 探针为什么故意用线性读出器？
#    A 线性训练最快，没有别的原因
#    B 线性读出器一定最准
#    C 读出器能力弱；连它都能读出，说明信息在特征里“摆得整齐”，不是读出器自己算出来的
#    D 非线性读出器在训练集上会过拟合，所以不能用
# q2 探针的 λ 和最终误差应该怎么得到？
#    A λ 在训练集内部用交叉验证选，误差在没参与任何选择的留出集上报告
#    B 在测试集上试多个 λ，报告最好的那个
#    C 都在训练集上算
#    D 训练集和测试集的误差取平均
# q3 冻结的 ResNet18 + WM 预测下一帧的特征，会发生表征坍塌吗？
#    A 会，只要是预测特征就会
#    B 只有加了重建损失才不会
#    C 不会：编码器不训练，目标是固定的，没法通过“都输出常数”作弊
#    D 取决于学习率
# q4 下面哪个**不是**防坍塌的办法？
#    A 重建损失
#    B EMA 目标编码器 + 停止梯度
#    C 方差—协方差正则
#    D 把学习率调大
# q5 spatial-bc 第一次运行，验证损失变成几千、训练损失却正常。最主要的原因是？
#    A 学习率太大
#    B 过拟合
#    C float16 精度不够
#    D 训练集里恒为 0 的维度按每一维标准化时除以≈0，验证集里一点点非零值就被放大上百万倍
# q6 空间特征直接展平（8192 维）接 MLP，比 1×1 卷积头差，主要原因是？
#    A 第一层参数多 10 倍、格子之间不共享权重，训练损失最低但验证最差——过拟合
#    B 空间信息没有用
#    C 没有做标准化
#    D 训练步数不够
# q7 11.7M 参数、Adam、float32 训练，权重 + 梯度 + 优化器状态大约多少（不含激活值）？
#    A 47 MB      B 94 MB      C 187 MB      D 4.7 GB
# q8 只微调 layer4 时，为什么可以把 layer3 的输出预先缓存？
#    A layer3 的输出很小
#    B conv1–layer3 冻结、BN 处于 eval 模式，同一张图的输出永远相同（前提：不做图像层面的增强）
#    C layer4 不需要输入
#    D 为了节省磁盘
# q9 本项目里微调 layer4（63 个训练 episode、500 次更新）的结果是？
#    A 明显好于冻结
#    B 显存不够，没跑起来
#    C 早停时的最好值与冻结持平或更差，之后很快过拟合；特征图平移增强能减轻过拟合但仍没超过冻结
#    D 发生了坍塌
# q10 Transformer 内部的各层能单独训练吗？
#    A 能，每层都可以单独训练
#    B 不能：中间层没有自己的目标；有自己目标的**模块**（如自编码器）才能单独训练
#    C 只有注意力层能
#    D 不能，所以 World Models 那种分开训练的做法不成立
# q11 NLP 里说的“embedding matrix”通常指什么？
#    A 编码器对一句话的输出
#    B 注意力权重矩阵
#    C 特征的协方差矩阵
#    D 词表大小 × 维度的查表参数矩阵，第 i 行就是第 i 个词的向量
# q12 finetune-layer4 里，主干与头同学习率时 layer4 权重移动约 19、探针中位误差 1.39 cm；主干十分之一学习率时移动约 3、1.11 cm。
#     最合理的解读是？
#    A 学习率越大，预训练特征被改得越多，这里位置信息也变差了（只有一个种子，属于提示而不是定论）
#    B 学习率对特征没有影响
#    C 小学习率导致了坍塌
#    D 探针坏了
QUIZ_PROBE = {f"q{i}": None for i in range(1, 13)}
