"""latent_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_latent_basics.py --file ~/Job/learning/exercises/latent_basics_answers.py
"""
import numpy as np


def l01_reconstruction_mse(x, x_hat):
    return float(np.mean((np.asarray(x) - np.asarray(x_hat)) ** 2))             # 所有元素的平方误差取平均


def l02_dead_dim_fraction(features, tol=1e-6):
    std = np.asarray(features).std(axis=0)                                      # 沿样本方向：每一维一个标准差
    return float((std < tol).mean())                                           # 用阈值，不用 == 0


def l03_kl_categorical(q, p, eps=1e-8):
    q, p = np.asarray(q, dtype=float), np.asarray(p, dtype=float)
    terms = np.where(q > 0, q * (np.log(np.maximum(q, eps)) - np.log(np.maximum(p, eps))), 0.0)   # q=0 的项为 0；p 先裁到 eps
    return terms.sum(axis=1)                                                    # 沿类别方向求和，每行一个 KL


def l04_imagine_rollout(dynamics, policy, s0, horizon):
    states, actions = [np.array(s0, dtype=float)], []                          # 先复制 s0，不改动输入
    for _ in range(horizon):
        a = np.asarray(policy(states[-1]), dtype=float)                        # 策略看"想象出来的"当前状态
        actions.append(a)
        states.append(np.asarray(dynamics(states[-1], a), dtype=float))        # 世界模型往前推一步
    return np.array(states), np.array(actions)


def l05_lambda_returns(rewards, values, gamma, lam):
    rewards, values = np.asarray(rewards, dtype=float), np.asarray(values, dtype=float)
    H = len(rewards)
    R = np.zeros(H)
    R[H - 1] = rewards[H - 1] + gamma * values[H]                              # 最后一步用 v_H 自举
    for t in range(H - 2, -1, -1):                                             # 倒着算
        R[t] = rewards[t] + gamma * ((1 - lam) * values[t + 1] + lam * R[t + 1])
    return R


QUIZ_LATENT = {"q1": "B", "q2": "D", "q3": "A", "q4": "C", "q5": "B", "q6": "D", "q7": "A", "q8": "C", "q9": "B", "q10": "D",
               "q11": "B", "q12": "C", "q13": "B", "q14": "A", "q15": "B", "q16": "C", "q17": "B", "q18": "C"}
