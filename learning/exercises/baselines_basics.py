"""d2-h6 配套练习：一步预测基线（复制 / 线性残差回归）里的核心知识点，拆成 14 道代码小题 + 10 道选择题。

先读笔记：notes/d2-h6-baselines.md（知识点、实现思路、容易出错的地方、面试问答）。读完再做题，效果最好。

怎么做
  1. 从 B01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。
     每题的"背景、例子、提示"都在函数说明里。只用 numpy，不需要 GPU，几秒钟就能跑完。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py        # 检查全部，没做的显示"尚未做"
         bash scripts/run.sh python ~/Job/learning/exercises/check_baselines_basics.py 2 9    # 只检查 B02、B09
     检查器会告诉你哪一项没过，以及往哪个方向改；它专门用"容易写错"的数据来测，所以过了说明你避开了那些坑。
  3. 实在做不出，先把提示再读一遍、自己在终端里试几行；还是不行再看 baselines_basics_answers.py。
  4. 想自己试几行代码时，用 `bash scripts/run.sh python`（交互式 Python）。

这些题分别在练什么（括号里是它在真实代码里的位置，文件在 learning/src/prediction_baselines.py）
  B01       单步转移的行号，不跨 episode                    （data_windows.window_starts / build_transitions）
  B02-B03   只用训练集的均值标准差做标准化，以及还原          （fit_scales / design_matrix / LinearResidual.predict）
  B04       按 episode 分组的 K 折                           （choose_lambda）
  B05-B06   预测"变化量"，再加回当前值                       （delta_targets / LinearResidual.predict）
  B07-B08   误差的口径：σ 单位的逐维 MSE、"均值之比"          （mse_per_dim）
  B09-B10   岭回归闭式解、截距不惩罚                         （Ridge）
  B11       在训练集内部选正则强度 λ                         （choose_lambda）
  B12       按 episode 重抽样的置信区间                      （bootstrap_ratio）
  B13       10 道选择题：最容易判断错的地方
  B14       把前面的零件串起来：一个迷你的完整基线流程          （run_baselines.py 的骨架）
"""
import numpy as np


# ============================================================ A. 数据：转移、标准化、分组
def b01_transition_rows(lengths):
    """【B01 单步转移的行号】多个 episode 的行首尾相接放在一张表里，lengths 是每个 episode 的长度（按表里的顺序）。
    返回整数数组：所有"下一行 t+1 仍在同一个 episode 里"的行 t 的行号，从小到大。

    背景：一步预测要成对的 (第 t 行, 第 t+1 行)。每个 episode 的最后一行没有"下一行"；
          如果直接取 t=0..N-2，会把 episode A 的最后一行和 episode B 的第一行配成一对——这是两个不相干的画面，数据就脏了。
    例子：lengths=[3, 2]。表有 5 行：A 占第 0,1,2 行，B 占第 3,4 行。可用的 t 是 0、1（配 1、2）和 3（配 4），返回 [0, 1, 3]。
          行 2 的下一行 3 属于另一个 episode，行 4 是表的最后一行，都不能用。
    提示：episode 起始行号 = 前面所有长度之和（np.cumsum）；每个 episode 贡献 起始行 + np.arange(长度 - 1)；长度为 1 的 episode 贡献 0 个。
          lengths 可能是空列表，这时返回空数组。
    """
    raise NotImplementedError


def b02_standardize_with_train(train, other, eps=1e-6):
    """【B02 只用训练集的统计量做标准化】train、other 都是形状 (n, D) 的数组（other 比如是验证集）。
    返回 (train_std, other_std)：两者都用"train 的"逐列均值和标准差做 (x - 均值) / (标准差 + eps)。不要改动输入。

    背景：验证集是用来模拟"没见过的新数据"的。如果用验证集自己的均值和标准差，等于让它偷看了自己的分布，
          而且训练集和验证集的尺度也不一致。所以：统计量只从训练集算（np.mean / np.std，按列，axis=0），然后同样地套到验证集上。
          eps 是防止某一列标准差为 0（整列常数）时除以 0。
    例子：train 每列均值约 5、标准差约 2；other 均值约 50 → other_std 的均值约 (50-5)/2 = 22.5，而不是 0。
    提示：mean = train.mean(axis=0)；std = train.std(axis=0)。
    """
    raise NotImplementedError


def b03_unstandardize(y, mean, std, eps=1e-6):
    """【B03 标准化的逆运算】已知 y = (x - mean) / (std + eps)，求回 x。

    背景：线性模型是在"标准化后的变化量"上拟合的，预测完要还原回原单位，才能加回当前状态、和真实的下一步比较。
    例子：x → y → b03_unstandardize(y, ...) 应该精确地回到 x（误差在浮点精度内）。
    提示：别漏了 + eps（std 很小时，漏掉它会产生肉眼看不出、但真实存在的偏差）。
    """
    raise NotImplementedError


def b04_group_folds(episode, k, seed):
    """【B04 按 episode 分组的 K 折】episode 是长度 n 的整数数组，第 i 个元素是第 i 行所属的 episode 编号（编号不一定从 0 连续）。
    返回长度 n 的整数数组 fold：每一行属于哪一折（0..k-1）。要求：
      - 同一个 episode 的所有行必须在同一折里；
      - 各折包含的 episode 个数相差不超过 1；
      - 先把 episode 编号用 np.random.default_rng(seed) 打乱再分配，所以换一个 seed 通常会得到不同的分法，同一个 seed 结果相同。

    背景：交叉验证要"留出一部分数据当考试"。相邻帧几乎一样，如果按帧随机留出，考试的帧和训练的帧来自同一条轨迹，
          等于考前泄题，成绩虚高，选出的超参数也偏向"死记硬背"。所以要整条 episode 一起留出。
    提示：ids = np.unique(episode)；rng = np.random.default_rng(seed)；rng.shuffle(ids)；第 i 个 episode 分到第 i % k 折；
          再把每一行映射回它所属 episode 的折号。
    """
    raise NotImplementedError


# ============================================================ B. 预测目标与评估口径
def b05_delta_target(cur, nxt):
    """【B05 变化量目标】返回 nxt - cur（形状不变，不改动输入）。

    背景：与其直接预测"下一步长什么样"，不如预测"下一步比这一步变了多少"（残差/增量）。变化量小、范围窄、好学；
          而且模型输出全 0 时恰好就是"复制基线"，两者天然可比。
    """
    raise NotImplementedError


def b06_predict_next(cur, delta_hat):
    """【B06 把预测的变化量加回去】返回预测的下一步 = cur + delta_hat（新数组，不改动输入）。

    例子：delta_hat 全为 0 时，结果就是复制基线（下一步 = 这一步）。
    """
    raise NotImplementedError


def b07_mse_per_dim_sigma(pred, true, train_std, eps=1e-6):
    """【B07 σ 单位的逐维均方误差】pred、true 形状 (n, D)，train_std 形状 (D,)（训练集里每一维自己的标准差）。
    返回形状 (D,) 的数组：第 d 维 = 在 n 行上取平均 ((pred - true)[:, d] / (train_std[d] + eps)) ** 2。

    背景：不同维度的量纲差很多（位置、角度、夹爪……），直接比 MSE 没有意义。把每一维的误差除以"它自己在训练集里的波动"，
          就变成了"错了几个标准差"，各维、各方法才可以放在一起比。要用训练集的标准差，不是验证集的。
    例子：某一维误差恒为 1、train_std=2 → 这一维是 (1/2)**2 = 0.25。
    提示：先除、再平方、最后沿着"行"那个方向取平均（axis=0）。
    """
    raise NotImplementedError


def b08_ratio_of_means(err_method, err_copy):
    """【B08 "比复制低多少"：均值之比】err_method、err_copy 是两个方法在各维上的 MSE（形状 (D,)）。
    返回 Python 浮点数 err_method.mean() / err_copy.mean()，即"总误差之比"（< 1 表示比复制好）。

    背景：报告里写"线性的误差是复制的 0.236 倍"用的是这个口径（先各自对维度取平均，再相除）。
          它和"每一维先算比值再取平均"不是一回事：后者会被"复制误差本来就很小的维度"拉得很偏。
    例子：err_method=[0.1, 0.001]，err_copy=[0.2, 0.004] → 0.101/0.204 ≈ 0.495（而逐维比值的平均是 (0.5+0.25)/2 = 0.375）。
    """
    raise NotImplementedError


# ============================================================ C. 岭回归
def b09_ridge_fit(X, Y, lam):
    """【B09 岭回归的闭式解】X 形状 (n, p)，Y 形状 (n, q)，lam ≥ 0 是正则强度。
    返回字典 {"W": (p, q), "xm": (p,), "ym": (q,)}：

        xm = X 各列的均值，ym = Y 各列的均值；  Xc = X - xm，Yc = Y - ym
        W  = (Xcᵀ Xc + lam · I)⁻¹ Xcᵀ Yc          （用 np.linalg.solve 解线性方程，不要自己求逆）

    背景：岭回归 = 最小二乘 + 对 W 的 L2 惩罚，防止特征多、样本少时过拟合。
          "截距不惩罚"的做法：先把 X、Y 都减去各自的均值（居中），在居中后的数据上解 W，截距由均值自然给出。
          如果偷懒给 X 加一列全 1 再统一惩罚，截距会被 lam 压向 0——当 Y 的平均值本来就很大时，预测整体偏低。
    提示：np.eye(p) 是 p×p 单位阵；Xc.T @ Xc 是 (p, p)；np.linalg.solve(A, B) 解 A·W = B。
    """
    raise NotImplementedError


def b10_ridge_predict(model, X):
    """【B10 用岭回归模型预测】model 是 b09_ridge_fit 返回的字典。返回 (X - xm) @ W + ym，形状 (n, q)。

    背景：和拟合时一样，要先减去"训练时"的 xm（不是 X 自己的均值），最后加回 ym。
    """
    raise NotImplementedError


# ============================================================ D. 选超参数与不确定性
def b11_cv_pick_lambda(X, Y, episode, lams, k=5, seed=7):
    """【B11 在训练集内部选 λ】用"按 episode 分组"的 K 折交叉验证，从候选 lams（列表）里选出 λ。
    对每个候选 λ：每一折留出一部分 episode 当考试，用其余的拟合（请调用你自己的 b09_ridge_fit），
    在留出的行上预测（b10_ridge_predict），算 平均平方误差 np.mean((预测 - Y) ** 2)。
    把 k 折的误差汇总成一个数（所有留出行的平方误差之和 ÷ 总行数），返回平均误差最小的那个 λ（取自 lams 的原值）。

    背景：λ 太小会过拟合，太大会欠拟合，要靠没参与拟合的数据来挑。注意只能用训练集内部的折，不能用验证集挑——
          验证集一旦参与"选择"，它报告的成绩就不再是无偏估计。折要按 episode 分（调用 b04_group_folds）。
    提示：fold = b04_group_folds(episode, k, seed)；for 每个 lam：for 每一折 f：tr = fold != f，ho = fold == f。
    """
    raise NotImplementedError


def b12_bootstrap_ratio(err_method, err_ref, episode, n_boot=2000, seed=7):
    """【B12 按 episode 重抽样的区间】err_method、err_ref 是长度 n 的数组：每个转移上两个方法的误差；episode 是每行所属的 episode 编号。
    目标量：比值 r = 误差总和(method) / 误差总和(ref)。返回 (下限, 上限)，即 n_boot 次重抽样得到的 r 的 2.5% 和 97.5% 分位数（浮点数）。

    重抽样方法：每次从"所有 episode"里有放回地抽 m 个（m=episode 个数），被抽到的 episode 的误差总和累加后算比值。
    背景：同一个 episode 里相邻转移高度相关，所以重抽样的单位必须是"整条 episode"。如果按行抽，等于假装有 n 个独立样本，区间会窄得不真实。
    提示：_, inv = np.unique(episode, return_inverse=True)；np.bincount(inv, weights=...) 得到每个 episode 的误差总和 s_m、s_r；
          pick = np.random.default_rng(seed).integers(0, m, size=(n_boot, m))；r = s_m[pick].sum(1) / s_r[pick].sum(1)；np.percentile(r, [2.5, 97.5])。
    """
    raise NotImplementedError


# ============================================================ E. 选择题：最容易判断错的地方
# 把 A、B、C 或 D 填进下面字典（字符串，如 "B"）。检查器答对了会解释为什么，答错了给一个思考方向。
# 题目：
#
# q1  验证集该怎么标准化？
#     A. 用验证集自己的均值和标准差      B. 用训练集的均值和标准差
#     C. 用全部数据（训练+验证+测试）的   D. 哪种都一样
#
# q2  在训练集内选 λ 时，为什么按 episode 分组做交叉验证，而不是随机抽帧？
#     A. 速度更快
#     B. 随机抽帧不能保证每折样本数相等
#     C. 没有区别
#     D. 同一 episode 的相邻帧几乎一样，随机抽帧会让"考试题"和"训练题"几乎相同，评估偏乐观，选出的 λ 也偏小
#
# q3  复制基线的 state 误差 0.00473，线性模型 0.00112。下面哪句话最准确？
#     A. 线性模型的误差是复制的约 23.6%，即降低了约 76%
#     B. 线性模型的误差是复制的 76%
#     C. 线性模型的准确率是 99.9%
#     D. 误差只降低了 0.0036，改进很小
#
# q4  交叉验证选出的 λ 恰好是候选网格里最小（或最大）的那个，说明什么？
#     A. 模型已经最优              B. 数据有 bug
#     C. 网格可能没覆盖到真正的最优，应该把网格往那个方向扩大再选
#     D. 没有意义
#
# q5  为什么预测"变化量 Δ=下一步-当前"，而不是直接预测下一步？
#     A. 线性回归只能预测差值
#     B. Δ 的范围小、好学，而且预测全 0 就是复制基线，方便直接比较
#     C. 因为下一步是未知的
#     D. 这样就不用标准化了
#
# q6  把训练集里的动作随机打乱后重新拟合，验证集 state 误差从 0.00112 变成 0.00296（≈ 不用动作时的 0.00297）。这说明？
#     A. 模型用到的是"动作与状态变化的真实配对"，打乱后优势消失，这是一个有力的合理性检查
#     B. 代码有 bug                C. 打乱后模型更好            D. 动作对预测没用
#
# q7  你在验证集上试了 5 种超参数／特征设置，挑成绩最好的那个当结果报告。问题是什么？
#     A. 没问题                    B. 应该再多试几次            C. 验证集太小
#     D. 验证集参与了"选择"，这个成绩偏乐观、不再是无偏估计；应该在训练集内部选，验证/测试只用来报告
#
# q8  latent 上"用动作 / 不用动作"的误差比是 0.998，95% 区间 [0.996, 0.999]（不含 1）。最合适的结论是？
#     A. 动作对 latent 预测有显著且重要的帮助
#     B. 动作对 latent 完全无用，可以丢掉
#     C. 统计上能分开，但只差 0.2%，实际可以忽略；而且只说明"线性模型 + 单帧特征"下如此
#     D. 区间太窄，说明结果不可信
#
# q9  区间为什么要按 episode 整条重抽样，不能按行（转移）重抽样？
#     A. 同一 episode 里相邻转移高度相关，按行抽样假装有 1557 个独立样本，区间会窄得不真实
#     B. 行太多，算得慢           C. 没有区别                  D. 按行更准
#
# q10 岭回归的 λ 取到极大（比如 1e16），预测会变成什么？
#     A. 全 0                      B. 随机数                    C. 发散
#     D. 当前值 + 训练集的平均变化量（W 被压成 0，只剩不被惩罚的截距），接近复制基线
QUIZ_PITFALLS = {"q1": None, "q2": None, "q3": None, "q4": None, "q5": None,
                 "q6": None, "q7": None, "q8": None, "q9": None, "q10": None}


# ============================================================ F. 串起来
def b14_mini_pipeline(cur_tr, a_tr, nxt_tr, cur_va, a_va, nxt_va, lam):
    """【B14 迷你完整流程】cur_*：(n, D) 当前状态；a_*：(n, A) 动作；nxt_*：(n, D) 真实的下一步状态；_tr 是训练、_va 是验证。
    返回字典 {"copy": 复制基线的平均误差, "ridge": 线性残差回归的平均误差, "ratio": ridge/copy}，都是 Python 浮点数。步骤（请调用你前面写的函数）：

      1. 输入：X = 横向拼接 [标准化(cur), 标准化(a)]，统计量只来自训练集（b02_standardize_with_train 一次处理一个数组：
         b02(cur_tr, cur_va) 得到 (训练, 验证) 两份，a 同理；用 np.concatenate([...], axis=1) 拼接）；
      2. 目标：d_tr = b05_delta_target(cur_tr, nxt_tr)；自己算 d_mean = d_tr.mean(0)、d_std = d_tr.std(0)（后面还原要用，b02 不返回它们），
         Y_tr = (d_tr - d_mean) / (d_std + 1e-6)；
      3. 用 b09_ridge_fit(X_tr, Y_tr, lam) 拟合；用 b10_ridge_predict 预测验证集的标准化变化量；
      4. 还原：b03_unstandardize 回到原单位，得到 delta_hat；next_hat = b06_predict_next(cur_va, delta_hat)；
      5. 评估：误差单位是"训练集里 cur 每一维自己的标准差"（np.std(cur_tr, axis=0)），用 b07_mse_per_dim_sigma；
         复制基线的预测是 cur_va 本身；每个方法再对维度取平均得到一个数；ratio 用 b08_ratio_of_means 的口径。

    背景：这就是 run_baselines.py 的骨架。每一步只要有一处用错数据（比如拿验证集的统计量、漏还原），数字就会悄悄变样。
    小知识：对岭回归来说，目标 Y（这里的变化量）做不做标准化，预测结果完全一样（每一列独立回归，缩放和平移都能被吸收）；
          输入 X 必须标准化（惩罚项与 X 的尺度有关）。所以第 2 步 Y 的统计量用训练集还是验证集，结果碰巧一样——但请仍然用训练集，养成习惯。
    """
    raise NotImplementedError
