"""latent_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_latent_basics.py --file ~/Job/learning/exercises/latent_basics_answers.py
"""
import numpy as np


def l01_reconstruction_mse(x, x_hat):
    """参考实现：x 是原观测，x_hat 是解码器还原出的观测，两者形状相同（可以是任意形状，例如 (N, 3, H, W) 的图像）。
    返回 Python 浮点数：对**所有元素**的 (x - x_hat)² 取平均。不要改动输入。"""
    return float(np.mean((np.asarray(x) - np.asarray(x_hat)) ** 2))             # 所有元素的平方误差取平均


def l02_dead_dim_fraction(features, tol=1e-6):
    """参考实现：features 形状 (n, d)：n 个样本、d 维特征。返回 Python 浮点数：在 n 个样本上标准差小于 tol 的"维度"所占的比例（0..1）。"""
    std = np.asarray(features).std(axis=0)                                      # 沿样本方向：每一维一个标准差
    return float((std < tol).mean())                                           # 用阈值，不用 == 0


def l03_kl_categorical(q, p, eps=1e-8):
    """参考实现：q、p 形状都是 (n, k)：n 行，每行是 k 个类别的概率（每行加起来为 1）。
    返回形状 (n,) 的数组：每一行的 KL(q ‖ p) = Σ_k q_k · (log q_k − log p_k)。约定：
        · q_k = 0 的项贡献 0（因为 0·log 0 := 0，不能算出 nan）；
        · p 先做 p = max(p, eps) 再取对数，避免 log(0)。
    背景：RSSM 里用 KL 让"先验"（不看观测的预测）逼近"后验"（看着观测的结果）；DreamerV2/V3 的隐变量是类别型的。
    注意方向：KL(q‖p) 与 KL(p‖q) 不相等；这里是 q 对 p。
    例子：q=[0.5,0.5]，p=[0.9,0.1] → 0.5·ln(0.5/0.9) + 0.5·ln(0.5/0.1) ≈ 0.5108；q=[1,0]，p=[0.5,0.5] → ln 2 ≈ 0.6931（有限，不是 nan）。
    提示：用 np.where(q > 0, q * (np.log(np.maximum(q, eps)) - np.log(np.maximum(p, eps))), 0.0)；再沿着类别方向（axis=1）求和。"""
    q, p = np.asarray(q, dtype=float), np.asarray(p, dtype=float)
    terms = np.where(q > 0, q * (np.log(np.maximum(q, eps)) - np.log(np.maximum(p, eps))), 0.0)   # q=0 的项为 0；p 先裁到 eps
    return terms.sum(axis=1)                                                    # 沿类别方向求和，每行一个 KL


def l04_imagine_rollout(dynamics, policy, s0, horizon):
    """参考实现：dynamics(s, a) → 下一个状态（这是世界模型，**不是**真实环境）；policy(s) → 动作；s0 是起始状态（一维数组）。
    从 s0 出发，重复 horizon 次：a = policy(当前想象的状态)；s_next = dynamics(当前想象的状态, a)。
    返回 (states, actions)：states 形状 (horizon+1, D)，第 0 行是 s0，第 t+1 行是第 t 步想象出的下一状态；actions 形状 (horizon, A)。
    要求：policy 每一步看的是**想象出来的**当前状态（不是一直看 s0）；不改动 s0；只调用 dynamics 和 policy 各 horizon 次。"""
    states, actions = [np.array(s0, dtype=float)], []                          # 先复制 s0，不改动输入
    for _ in range(horizon):
        a = np.asarray(policy(states[-1]), dtype=float)                        # 策略看"想象出来的"当前状态
        actions.append(a)
        states.append(np.asarray(dynamics(states[-1], a), dtype=float))        # 世界模型往前推一步
    return np.array(states), np.array(actions)


def l05_lambda_returns(rewards, values, gamma, lam):
    """参考实现：rewards 长度 H（想象轨迹每一步的奖励 r_0..r_{H-1}）；values 长度 H+1（critic 对各状态的价值估计 v_0..v_H）。
    返回长度 H 的数组 R，R[t] 是第 t 步的 λ-回报，递推关系：
        R[H-1] = r[H-1] + gamma · v[H]                                 （最后一步：用 v_H 自举）
        R[t]   = r[t] + gamma · ( (1 - lam) · v[t+1] + lam · R[t+1] )   （t 从 H-2 倒着算到 0）
    背景：λ=0 时 R[t] = r[t] + gamma·v[t+1]（一步自举）；λ=1 时 R[t] 是整条轨迹的折扣奖励再加上末端的 gamma^(H-t)·v[H]。
          想象的视野只有 H 步，末端必须用价值 v_H 自举，不能假装轨迹到这里就结束了（回报为 0）。
    陷阱：倒着算（从最后一步往前）；用 v[t+1] 而不是 v[t]；别漏掉末端的 v[H]。
    例子：rewards=[1,2,3]，values=[0.5,1.0,1.5,2.0]，gamma=0.9，lam=0.8 → R[2]=3+0.9·2.0=4.8；R[1]=2+0.9·(0.2·1.5+0.8·4.8)=5.726；R[0]≈5.30272。"""
    rewards, values = np.asarray(rewards, dtype=float), np.asarray(values, dtype=float)
    H = len(rewards)
    R = np.zeros(H)
    R[H - 1] = rewards[H - 1] + gamma * values[H]                              # 最后一步用 v_H 自举
    for t in range(H - 2, -1, -1):                                             # 倒着算
        R[t] = rewards[t] + gamma * ((1 - lam) * values[t + 1] + lam * R[t + 1])
    return R


QUIZ_LATENT = {"q1": "B", "q2": "D", "q3": "A", "q4": "C", "q5": "B", "q6": "D", "q7": "A", "q8": "C", "q9": "B", "q10": "D",
               "q11": "B", "q12": "C", "q13": "B", "q14": "A", "q15": "B", "q16": "C", "q17": "B", "q18": "C"}
