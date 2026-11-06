"""d3-h4 配套练习：短训练里的"选 best、早停、吞吐记录、基线参照"，拆成 7 道代码小题 + 1 组选择题。

先读笔记：notes/d3-h4-bc-baseline.md（验证集怎么用、best 的选择、泛化差距、资源记录、容易出错的地方、面试问答）。

怎么做
  1. 从 T01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。
     每题的"背景、例子、提示"都在函数说明里。只用 numpy，几秒钟就能跑完。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_training_basics.py        # 检查全部，没做的显示"尚未做"
         bash scripts/run.sh python ~/Job/learning/exercises/check_training_basics.py 1 3    # 只检查 T01、T03
     检查器会告诉你哪一项没过，以及往哪个方向改；它专门用"容易写错"的情形来测。
  3. 实在做不出，先把提示再读一遍、自己在终端里试几行；还是不行再看 training_basics_answers.py。

这些题分别在练什么（括号里是它在真实脚本 scripts/run_bc_baseline.py 里的位置）
  T01  按验证损失选 best（含 NaN 陷阱）                    （保存 best.pt 的依据）
  T02  is_best 标记：严格刷新历史最小值                      （val.csv 的 is_best 列）
  T03  早停：连续多少次评估没有改善                          （常见的另一种停止规则）
  T04  更新次数与 epoch 的换算                               （"500 次更新约 19 个 epoch"）
  T05  吞吐：秒/更新、样本/秒                                （resource-log.csv）
  T06  "永远预测训练均值"的参照损失                           （基线参照）
  T07  相对基线降低了多少                                    （best 比基线低约 60%）
  T08  停止条件：先到的是更新次数还是时间上限                （stopped_by）
  T09  8 道选择题：最容易判断错的地方
"""
import math

import numpy as np


def t01_select_best(val_by_step):
    """【T01 按验证损失选 best】val_by_step 是字典 {评估的步数: 验证损失}（损失可能是 NaN）。
    返回验证损失最小的那个**步数**；如果有并列，取步数最小的；NaN 不参与比较；没有任何有限的损失就返回 None。

    背景：best 只能依据验证损失来选。训练中偶尔会出现 NaN，如果直接对含 NaN 的数据取 min，结果可能错得离谱
          （NaN 与任何数比较都是 False，min 会被 NaN"卡住"）。
    例子：{50: nan, 100: 0.9, 150: 0.8, 200: 0.8} → 150（并列取更早的）。
    提示：先过滤掉不是有限数的；再在剩下的里找最小；并列时取最小的步数。
    """
    raise NotImplementedError


def t02_is_best_flags(losses):
    """【T02 is_best 标记】losses 是按评估先后排列的验证损失列表。返回等长的 0/1 列表：第 i 个为 1 当且仅当
    losses[i] **严格小于**之前所有（有限的）损失，第一个有限的损失算 1；NaN 永远是 0；与历史最小值相等不算（0）。

    背景：训练过程中每次评估，只有刷新历史最小值时才保存一次 best checkpoint。
    例子：[1.0, 0.9, 0.95, 0.9, 0.8] → [1, 1, 0, 0, 1]（第 4 个 0.9 与历史最小值相等，不是严格刷新）。
    """
    raise NotImplementedError


def t03_early_stop_step(val_losses, patience):
    """【T03 早停】val_losses 是按评估先后排列的验证损失列表。早停规则：在某次评估之后，如果**连续 patience 次**评估
    都没有严格刷新历史最小值，就在第 patience 次未改善的那次评估时停止。返回触发停止时的评估序号（从 1 开始数）；从未触发返回 None。

    例子：[1.0, 0.9, 0.95, 0.93, 0.92, 0.91]，patience=3：第 2 次是最小值 0.9；之后第 3、4、5 次都没刷新 → 在第 5 次评估时停止 → 返回 5。
          （第 6 次的 0.91 虽然比 0.92 小，但已经停止了。）
    提示：维护 best 和"已连续未改善的次数"；刷新就把次数清零。
    """
    raise NotImplementedError


def t04_epochs_covered(updates, batch_size, n_samples):
    """【T04 更新次数与 epoch】返回 (updates_per_epoch, epochs)：
        updates_per_epoch = 走完一遍全部样本需要多少次更新（不丢最后一个不满的 batch，所以是向上取整），Python int；
        epochs            = updates 次更新一共"看了"多少遍训练集 = updates × batch_size ÷ n_samples，Python 浮点数。
    例子：updates=500, batch_size=256, n_samples=6758 → (27, 18.94…)：6758/256 = 26.4，向上取整 27；500×256/6758 ≈ 18.94。
    陷阱：用整除 // 会把 26.4 变成 26，少算一次。
    """
    raise NotImplementedError


def t05_throughput(n_updates, batch_size, train_seconds):
    """【T05 吞吐】返回字典 {"sec_per_update": 每次更新的秒数, "samples_per_sec": 每秒处理的样本数}，都是 Python 浮点数。
    train_seconds 是只算训练步的耗时。
    例子：n_updates=500, batch_size=256, train_seconds=2.35 → sec_per_update=0.0047，samples_per_sec≈54468。
    背景：吞吐用来安排后台训练的预算。如果拿"含读数据和评估的总耗时"来算，吞吐会被低估。
    """
    raise NotImplementedError


def t06_baseline_loss(Y_val, grip_train_mean, grip_weight=1.0):
    """【T06 "永远预测训练均值"的参照损失】Y_val 形状 (n, 7)：验证集的标准化标签（前 6 维是连续量，已用训练统计量标准化；第 7 维是夹爪）。
    参照模型：连续 6 维一律预测 0（标准化后训练均值就是 0），夹爪一律预测 grip_train_mean（训练集夹爪标签的均值）。
    返回它在验证集上的总损失（Python 浮点数）：
        cont = mean(Y_val[:, :6] ** 2)，grip = mean((Y_val[:, 6] - grip_train_mean) ** 2)，total = cont + grip_weight * grip。
    背景：它代表"什么都没学"的水平；模型的验证损失要和它比才有意义。
    陷阱：不能用验证集自己的均值做预测（那是偷看验证集，会让参照变得太好）。
    """
    raise NotImplementedError


def t07_skill_score(model_loss, baseline_loss):
    """【T07 相对基线降低了多少】返回 1 - model_loss / baseline_loss（Python 浮点数）：正数表示比基线好、数值就是降低的比例；0 表示持平；负数表示比基线还差。
    例子：model=0.8118, baseline=2.0235 → 0.5988（降低约 60%）；model=3.0, baseline=2.0 → -0.5。
    陷阱：写成 baseline/model 或 (baseline - model)/model。
    """
    raise NotImplementedError


def t08_stopped_by(elapsed_seconds, updates_done, max_updates, max_minutes):
    """【T08 先到哪个上限】训练有两个上限：更新次数和时间。返回字符串：
        "max_updates"：updates_done >= max_updates（更新次数先到，或两者同时到）；
        "max_minutes"：否则，如果 elapsed_seconds >= max_minutes × 60；
        None：两个上限都没到（还可以继续）。
    例子：(10, 500, 500, 20) → "max_updates"；(1300, 100, 500, 20) → "max_minutes"；(100, 100, 500, 20) → None；(1200, 100, 500, 20) → "max_minutes"。
    陷阱：时间上限的单位是分钟，elapsed 的单位是秒，要换算。
    """
    raise NotImplementedError


# ============================================================ 选择题：最容易判断错的地方
# 把 A、B、C 或 D 填进下面字典（字符串，如 "B"）。检查器答对了会解释为什么，答错了给一个思考方向。
# 题目：
#
# q1  为什么挑 best 只能用验证集，不能用测试集？
#     A. 验证集更大     B. 测试集不方便读取
#     C. 用来挑选的数据就不再是无偏的评估数据；测试集要留到最后，只做一次报告，不参与任何选择
#     D. 没有区别
#
# q2  训练损失一路下降，验证损失在第 150 步附近就基本走平。说明什么？
#     A. 训练代码有 bug
#     B. 更多的训练主要在降低训练损失（泛化差距在扩大），对没见过的 episode 帮助很小；这是需要如实记录的现象
#     C. 验证集太容易     D. 应该把验证集并入训练
#
# q3  第 300、400、450、500 步的验证损失是 0.8142、0.8154、0.8118、0.8239。应该怎么读？
#     A. 第 450 步本质上最好     B. 第 500 步一定最差     C. 应该继续训练到更低
#     D. 它们的差别（< 0.012）在噪声范围内，应读作"第 300 步之后基本持平"；best 的选择有噪声，不能夸大
#
# q4  为什么要记录"永远预测训练均值"的参照损失？
#     A. 它给出"什么都没学"的水平，模型的验证损失要和它比才有意义（这里 2.02 → 0.81，降低约 60%）
#     B. 为了凑数     C. 因为它训练更快     D. 因为它就是最佳策略
#
# q5  验证损失降到了 0.81，能说明闭环成功率高吗？
#     A. 能     B. 能，因为它比基线低
#     C. 不能：它只是离线的单步动作拟合；闭环里小误差会累积（分布偏移、复合误差），成功率没有测量
#     D. 只要夹爪符号准确率有 93% 就一定能
#
# q6  资源日志里为什么要把"训练耗时"和"墙钟总耗时"分开记？
#     A. 没有区别
#     B. 训练耗时（只算训练步）才能得出秒/更新和吞吐；墙钟总耗时还包含读数据、评估、建模，用它算吞吐会低估
#     C. 为了让表格更长     D. 因为 GPU 不能计时
#
# q7  峰值显存 25.6 MB 来自 torch.cuda.max_memory_allocated，它代表什么？
#     A. PyTorch 分配器分配过的张量显存的峰值；不含 CUDA 上下文等，不等于 nvidia-smi 看到的占用
#     B. 整张显卡的占用     C. 显卡的总容量     D. 只是估计值，和实际无关
#
# q8  为什么除了 best 还要保存 last？
#     A. 为了让文件更多     B. last 一定比 best 好     C. 为了替代 best
#     D. 保存最终状态，便于续训、与 best 对比；汇报以验证选出的 best 为准，last 不是"最优"
QUIZ_TRAINING = {"q1": None, "q2": None, "q3": None, "q4": None, "q5": None, "q6": None, "q7": None, "q8": None}
