"""概念配套练习：编码器／解码器／隐状态，以及"在世界模型想象里训练策略"，拆成 5 道代码小题 + 1 组选择题。

先读两份笔记：
  notes/concept-encoder-decoder-latent.md   （编码器、解码器、坍塌、后验与先验）
  notes/concept-wm-policy-coupling.md       （WM 与策略的三种配合方式、想象里训练、λ-回报）

怎么做
  1. 从 L01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。只用 numpy，几秒钟就能跑完。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_latent_basics.py        # 检查全部，没做的显示"尚未做"
         bash scripts/run.sh python ~/Job/learning/exercises/check_latent_basics.py 3 5    # 只检查 L03、L05
  3. 实在做不出，先把提示再读一遍；还是不行再看 latent_basics_answers.py。

这些题分别在练什么
  L01  重建均方误差                                  （解码器的训练信号）
  L02  死维度占比                                    （检查特征有没有坍塌）
  L03  类别分布的 KL 散度                            （RSSM 里先验与后验的距离）
  L04  在模型里"想象"一条轨迹                         （想象里训练策略的第 2 步）
  L05  λ-回报                                        （想象里训练策略的第 3 步）
  L06  10 道选择题：最容易判断错的地方
"""
import numpy as np


def l01_reconstruction_mse(x, x_hat):
    """【L01 重建均方误差】x 是原观测，x_hat 是解码器还原出的观测，两者形状相同（可以是任意形状，例如 (N, 3, H, W) 的图像）。
    返回 Python 浮点数：对**所有元素**的 (x - x_hat)² 取平均。不要改动输入。

    背景：重建损失是解码器的训练信号，要求隐状态保留足够的信息才能还原。
    例子：x=[[1,2],[3,4]]，x_hat=[[1,1],[5,4]] → (0 + 1 + 4 + 0) / 4 = 1.25。
    陷阱：用 sum（数值随图像大小变化）、用绝对值而不是平方。
    """
    raise NotImplementedError


def l02_dead_dim_fraction(features, tol=1e-6):
    """【L02 死维度占比】features 形状 (n, d)：n 个样本、d 维特征。返回 Python 浮点数：在 n 个样本上标准差小于 tol 的"维度"所占的比例（0..1）。

    背景：某一维在所有样本上几乎都是常数，说明这一维不携带信息（"死"了）；大量维度死了是表征坍塌的症状。
    陷阱：① 标准差要沿着样本方向（axis=0）算，得到 d 个数；沿着特征方向算会得到 n 个数，含义完全不同；
          ② 整列常数（比如整列都是 0.1）的标准差是 1e-17 而不是 0，不能用 `== 0` 判断，要和 tol 比较。
    例子：4 列：整列 0.1、整列 0、正常变化、很小但真实的变化（标准差约 1e-3）；tol=1e-6 → 2/4 = 0.5。
    """
    raise NotImplementedError


def l03_kl_categorical(q, p, eps=1e-8):
    """【L03 类别分布的 KL 散度】q、p 形状都是 (n, k)：n 行，每行是 k 个类别的概率（每行加起来为 1）。
    返回形状 (n,) 的数组：每一行的 KL(q ‖ p) = Σ_k q_k · (log q_k − log p_k)。约定：
        · q_k = 0 的项贡献 0（因为 0·log 0 := 0，不能算出 nan）；
        · p 先做 p = max(p, eps) 再取对数，避免 log(0)。
    背景：RSSM 里用 KL 让"先验"（不看观测的预测）逼近"后验"（看着观测的结果）；DreamerV2/V3 的隐变量是类别型的。
    注意方向：KL(q‖p) 与 KL(p‖q) 不相等；这里是 q 对 p。
    例子：q=[0.5,0.5]，p=[0.9,0.1] → 0.5·ln(0.5/0.9) + 0.5·ln(0.5/0.1) ≈ 0.5108；q=[1,0]，p=[0.5,0.5] → ln 2 ≈ 0.6931（有限，不是 nan）。
    提示：用 np.where(q > 0, q * (np.log(np.maximum(q, eps)) - np.log(np.maximum(p, eps))), 0.0)；再沿着类别方向（axis=1）求和。
    """
    raise NotImplementedError


def l04_imagine_rollout(dynamics, policy, s0, horizon):
    """【L04 在模型里想象一条轨迹】dynamics(s, a) → 下一个状态（这是世界模型，**不是**真实环境）；policy(s) → 动作；s0 是起始状态（一维数组）。
    从 s0 出发，重复 horizon 次：a = policy(当前想象的状态)；s_next = dynamics(当前想象的状态, a)。
    返回 (states, actions)：states 形状 (horizon+1, D)，第 0 行是 s0，第 t+1 行是第 t 步想象出的下一状态；actions 形状 (horizon, A)。
    要求：policy 每一步看的是**想象出来的**当前状态（不是一直看 s0）；不改动 s0；只调用 dynamics 和 policy 各 horizon 次。

    背景：这就是"在世界模型的想象里训练策略"的第 2 步：不跟真实环境交互，用模型一步步往前推。
    例子：dynamics = lambda s, a: s + a；policy = lambda s: -0.5 * s；s0=[1.0, 2.0]；horizon=3 → states 依次是 s0、0.5·s0、0.25·s0、0.125·s0。
    提示：states = [s0 的副本]；for 每一步：a = policy(states[-1])；states.append(dynamics(states[-1], a))；最后 np.array。
    """
    raise NotImplementedError


def l05_lambda_returns(rewards, values, gamma, lam):
    """【L05 λ-回报】rewards 长度 H（想象轨迹每一步的奖励 r_0..r_{H-1}）；values 长度 H+1（critic 对各状态的价值估计 v_0..v_H）。
    返回长度 H 的数组 R，R[t] 是第 t 步的 λ-回报，递推关系：
        R[H-1] = r[H-1] + gamma · v[H]                                 （最后一步：用 v_H 自举）
        R[t]   = r[t] + gamma · ( (1 - lam) · v[t+1] + lam · R[t+1] )   （t 从 H-2 倒着算到 0）
    背景：λ=0 时 R[t] = r[t] + gamma·v[t+1]（一步自举）；λ=1 时 R[t] 是整条轨迹的折扣奖励再加上末端的 gamma^(H-t)·v[H]。
          想象的视野只有 H 步，末端必须用价值 v_H 自举，不能假装轨迹到这里就结束了（回报为 0）。
    陷阱：倒着算（从最后一步往前）；用 v[t+1] 而不是 v[t]；别漏掉末端的 v[H]。
    例子：rewards=[1,2,3]，values=[0.5,1.0,1.5,2.0]，gamma=0.9，lam=0.8 → R[2]=3+0.9·2.0=4.8；R[1]=2+0.9·(0.2·1.5+0.8·4.8)=5.726；R[0]≈5.30272。
    """
    raise NotImplementedError


# ============================================================ 选择题：最容易判断错的地方
# 把 A、B、C 或 D 填进下面字典（字符串，如 "B"）。检查器答对了会解释为什么，答错了给一个思考方向。
# 题目：
#
# q1  解码器在世界模型里的主要作用是什么？
#     A. 在使用时把观测转换成隐状态
#     B. 提供训练信号（要求能从隐状态还原观测）并用于可视化；一般的实现里挑动作时不需要它
#     C. 直接输出动作        D. 加快编码器的推理
#
# q2  如果只训练编码器、没有任何约束，最容易出现什么问题？
#     A. 过拟合     B. 梯度爆炸     C. 显存不足
#     D. 表征坍塌：编码器对所有输入输出几乎相同的常数，什么信息也没保留
#
# q3  Dreamer 式世界模型里，完整的隐状态是什么？
#     A. (h, z)：确定性的循环记忆 + 随机隐变量
#     B. 编码器的输出     C. 解码器的输出     D. 原始图像
#
# q4  在"想象"未来（没有真实观测）时，随机隐变量 z 来自哪里？
#     A. 后验（看着观测）     B. 解码器
#     C. 先验（只靠循环记忆预测）     D. 随机噪声，与历史无关
#
# q5  本项目路线图目前的设计里，WM 和策略是什么关系？
#     A. 策略把 WM 的预测当作输入，直接输出动作
#     B. 策略出候选动作，WM 对每个候选预测未来，评分头排序并选择；策略并不直接吃 WM 的预测
#     C. 策略完全在 WM 的想象里训练     D. WM 取代策略
#
# q6  "在 WM 想象里训练策略"和"把 WM 的预测当作策略的输入"，最大的区别是什么？
#     A. 没有区别     B. 前者需要图像，后者不需要     C. 后者训练更快
#     D. 前者里 WM 只是训练时的模拟器，使用时策略只看当前隐状态、不跑 WM；后者使用时也要运行 WM，预测是策略输入的一部分
#
# q7  在想象里训练的策略，最大的风险是什么？
#     A. model exploitation：策略钻 WM 的预测错误，想象里回报很高、真实里表现很差
#     B. 显存太小     C. 示教太多     D. 学习率太大
#
# q8  在想象里训练策略，需要而"全部成功的示教"里没有的是什么？
#     A. 图像     B. 动作
#     C. 奖励／成败信号，特别是失败样本
#     D. 状态
#
# q9  我们的冻结 ResNet18 没有解码器，为什么仍然可以训练 WM？
#     A. 不可以
#     B. WM 在特征空间预测未来，用预测误差、动作消融和评分头来评价；代价是看不到预测出的图像
#     C. 因为 ResNet18 自带解码器     D. 因为 WM 不需要编码器
#
# q10 RSSM 里的 KL 散度项主要用来做什么？
#     A. 提高图像清晰度     B. 加快训练     C. 降低显存
#     D. 让先验（不看观测的预测）逼近后验（看着观测的结果），这样想象时只用先验也靠谱
QUIZ_LATENT = {"q1": None, "q2": None, "q3": None, "q4": None, "q5": None, "q6": None, "q7": None, "q8": None, "q9": None, "q10": None}
