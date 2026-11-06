"""d3-h3 配套练习：BC 过拟合小实验里用到的核心写法，拆成 8 道代码小题 + 1 组选择题。

先读笔记：notes/d3-h3-overfit-test.md（为什么要做过拟合测试、它能抓什么和抓不到什么、夹爪与裁剪的处理、容易出错的地方、面试问答）。

怎么做
  1. 从 O01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。
     每题的"背景、例子、提示"都在函数说明里。用 numpy / torch，在 CPU 上几秒钟就能跑完。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_overfit_basics.py        # 检查全部，没做的显示"尚未做"
         bash scripts/run.sh python ~/Job/learning/exercises/check_overfit_basics.py 3 6    # 只检查 O03、O06
     检查器会告诉你哪一项没过，以及往哪个方向改；它专门用"容易写错"的情形来测。
  3. 实在做不出，先把提示再读一遍、自己在终端里试几行；还是不行再看 overfit_basics_answers.py。

这些题分别在练什么（括号里是它在真实脚本 scripts/run_bc_overfit.py 里的位置）
  O01  损失降到初始的某个比例，需要几步                    （metrics 里的 first_step_loss_below_*）
  O02  判断一条损失曲线"正常下降"                           （check_bc_overfit.py 的损失检查）
  O03  夹爪的符号准确率                                      （gripper_sign_accuracy）
  O04  裁剪报告：多少预测超出范围、被改动了多少              （pred_outside_unit_before_clip_fraction）
  O05  误差除以真实标准差，让各维可比                        （mae_over_true_std_continuous）
  O06  标签错位一帧的对照实验                                （--control shift）
  O07  挑出选定 episode 的行，保持原始顺序                   （固定顺序、不 shuffle）
  O08  "拿一个小 batch 反复训练"的通用诊断                   （过拟合测试本身）
  O09  8 道选择题：最容易判断错的地方
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def o01_first_step_below(losses, frac):
    """【O01 第几步降到初始的 frac 倍以下】losses 是每一步的损失列表（第 1 个元素是第 1 步）。
    返回第一个满足 losses[i] < frac * losses[0] 的"步数"（从 1 开始数，Python int）；从没满足就返回 None。

    背景：用"降到初始的一半／十分之一要几步"描述收敛速度，比只看最后一个数更直观。
    例子：losses=[2.0, 1.5, 0.9, 0.4]，frac=0.5 → 第 3 步（0.9 < 1.0）；frac=0.1 → None（0.4 不小于 0.2）。
    注意：是"严格小于"。第 1 步本身不算（它等于 1 倍，不会小于 frac<1 倍）。
    """
    raise NotImplementedError


def o02_loss_curve_ok(losses, drop_ratio=0.05):
    """【O02 损失曲线是否正常】losses 是每一步的损失列表。返回 True 当且仅当：
    ① 所有损失都是有限数（没有 NaN、没有 ±inf——**中间任何一步**出现都算不合格）；② 最后一步的损失 < drop_ratio × 第一步的损失。

    背景：只比较"最后一个数是否小于第一个数"会漏掉中途出现过 NaN 的曲线（NaN 之后如果又恢复，最后一个数看起来仍然正常）。
    例子：[2.0, 1.0, 0.05] → True；[2.0, nan, 0.05] → False；[2.0, 1.5, 1.2] → False（没降够）。
    提示：先 np.isfinite(...).all()，再比较首尾。返回 Python bool。
    """
    raise NotImplementedError


def o03_sign_accuracy(pred, true):
    """【O03 夹爪的符号准确率】pred、true 是长度 n 的一维数组；true 里只有 -1 和 +1。
    返回 Python 浮点数：np.sign(pred) 与 true 相等的比例。预测值恰好等于 0 时 np.sign 是 0，不等于 ±1，算错。

    背景：夹爪是开关量。预测值是连续的（可能是 0.97、-1.02），逐位相等几乎永远不成立；要看的是"开还是合"，也就是符号对不对。
    例子：pred=[0.9, -0.3, 0.0, 0.2]，true=[1, -1, 1, -1] → 前两个对，后两个错 → 0.5。
    陷阱：用 pred == true 得到接近 0 的"准确率"。
    """
    raise NotImplementedError


def o04_clip_report(pred_raw, lo, hi):
    """【O04 裁剪报告】pred_raw 形状 (n, D)（还没有裁剪的预测）。返回字典：
        {"frac_outside": 形状 (D,)，每一维"超出 [lo, hi] 的样本所占比例"（严格超出：< lo 或 > hi）,
         "max_change":  形状 (D,)，每一维"裁剪造成的最大改动" max |pred - clip(pred, lo, hi)|}
    背景：裁剪（clamp）会悄悄改动预测；报告里要说清楚改了多少、改在哪一维。
    例子：某一维 [1.04, 0.5, -1.2]，范围 [-1, 1] → 超出比例 2/3，最大改动 0.2。
    陷阱：只检查上界、忘了下界；比例是对样本（axis=0）取平均，不是对维度。
    """
    raise NotImplementedError


def o05_mae_over_std(pred, true):
    """【O05 误差除以真实标准差】pred、true 形状 (n, D)。返回形状 (D,)：每一维 平均绝对误差 ÷ true 在这一维的标准差（np.std，ddof=0）。

    背景：各维动作的量级差很多（平移 0.4、旋转 0.04）。直接比平均绝对误差没有意义；除以该维真实动作自己的波动，才可以放在一起比。
    陷阱：除以 pred 的标准差（预测可能整体偏小，会把误差掩盖掉）；沿错的轴取平均。
    """
    raise NotImplementedError


def o06_shift_labels(Y, episode):
    """【O06 标签错位一帧（对照实验）】Y 形状 (n, D) 是每一行的标签；episode 形状 (n,)，同一个 episode 的行是连续的一段。
    返回新数组：每一行的标签换成"下一行的标签"，但**只有下一行属于同一个 episode 时才换**；每个 episode 的最后一行保持不变。不改动输入。

    背景：这是一个故意制造的错误，用来检验"过拟合测试能不能发现标签错位"。如果不检查 episode，上一个 episode 的最后一行会拿到下一个 episode 第一行的标签。
    例子：Y=[[0],[1],[2],[10],[11]]，episode=[0,0,0,1,1] → [[1],[2],[2],[11],[11]]。
    提示：same = episode[1:] == episode[:-1]；out = Y.copy()；out[:-1][same] = Y[1:][same]。
    """
    raise NotImplementedError


def o07_select_rows(episode, chosen):
    """【O07 挑出选定 episode 的行】episode 是长度 n 的整数数组（每一行属于哪个 episode），chosen 是选定的 episode 编号列表。
    返回整数数组：所有 episode 属于 chosen 的行的下标，**保持原来的顺序**（从小到大），不打乱、不按 chosen 的顺序重排。

    背景：过拟合实验要"固定顺序"。按 chosen 的顺序逐个 episode 拼接，或者用 set/随机，都会改变样本顺序，让实验不可复现、也不好和原表对照。
    例子：episode=[3,1,3,2,1]，chosen=[1,3] → [0,1,2,4]（不是 [1,4,0,2]）。
    提示：np.where(np.isin(episode, chosen))[0]。
    """
    raise NotImplementedError


def o08_can_overfit(make_model, X, Y, steps, lr, seed):
    """【O08 "能不能把一个小 batch 背下来"】这是过拟合测试本身。要求：
      1. torch.manual_seed(seed)，然后 model = make_model()（先设种子再建模型，初始化才可复现）；
      2. 用 torch.optim.Adam(model.parameters(), lr)，在**同一个** batch (X, Y) 上做 steps 次更新，每次的损失是 F.mse_loss(model(X), Y)；
         每次更新的顺序：zero_grad → 前向算损失 → backward → step；
      3. 返回 (first_loss, last_loss)：第 1 次更新**前**算出的损失，和第 steps 次更新**前**算出的损失（都是 Python 浮点数）。
    不要改动 X、Y。
    背景：一个正确的训练流程应该能把很小的数据拟合得很好。降不下去，说明数据、标签、模型容量、学习率或梯度有问题。
    提示：每一步先算损失 loss（这就是"更新前"的损失），记录它，再 backward 和 step。
    """
    raise NotImplementedError


# ============================================================ 选择题：最容易判断错的地方
# 把 A、B、C 或 D 填进下面字典（字符串，如 "B"）。检查器答对了会解释为什么，答错了给一个思考方向。
# 题目：
#
# q1  为什么在正式训练之前，先做一个"只用 1–2 条数据"的过拟合测试？
#     A. 为了得到最好的策略
#     B. 这是个便宜的健全性检查：流程正确的话应该能把极小的数据拟合得很好；降不下去，就说明数据、标签、梯度、学习率里有问题，值得先查
#     C. 为了节省显存          D. 为了让验证损失更低
#
# q2  过拟合测试里，损失从 2.149 降到了 0.0031。能说明什么？
#     A. 策略学会了任务，成功率很高
#     B. 策略的泛化很好             C. 可以直接拿去上机器人
#     D. 只说明训练流程是通的（接口、梯度、优化器没有明显堵塞）；它背下了这几条数据，没有泛化证据，也没有任何闭环成功率
#
# q3  如果标签整体错位了一帧（用 a_{t+1} 当 a_t 的标签），过拟合测试会发现问题吗？
#     A. 发现不了：示教动作序列很平滑，错位一帧的标签几乎一样好拟合（我们实测错位后同样降到 0.0036），所以标签对不对要靠独立的对齐核对
#     B. 一定会发现，损失会降不下去
#     C. 会发现，因为损失会变成 NaN        D. 会发现，因为梯度范数会变大
#
# q4  标签完全随机打乱后，200 步内损失也能明显下降（实测 2.13 → 0.065）。这说明？
#     A. 随机标签其实有规律             B. 代码有 bug
#     C. 20 万参数的网络容量足够大，能把 220 个样本"背"下来，所以"能过拟合"并不证明标签有意义
#     D. 学习率太低
#
# q5  过拟合测试里，损失跑了 50 步几乎一动不动。最该先查什么？
#     A. 换更大的显卡
#     B. 先查"喂进去的东西"：标签和输入是否对、是否有梯度（梯度是否为 None 或全 0）、学习率是否合理、是否忘了 zero_grad／step
#     C. 直接把训练步数加到一万步       D. 先去调验证集
#
# q6  这个实验为什么用 CPU、全部样本一个 batch、固定顺序、不加数据增广？
#     A. 去掉所有随机因素，结果可复现，出问题时容易定位原因
#     B. 为了训练更快             C. 为了得到更好的泛化           D. 因为 GPU 不能训练 MLP
#
# q7  200 步结束时，损失曲线还在下降，没有走平。报告里应该怎么写？
#     A. 写"已收敛"             B. 偷偷多训练到走平再汇报
#     C. 如实写"没有训练到收敛，停在路线图规定的 200 步上限"，并说明结论只是"流程通"，不依赖是否收敛
#     D. 不用提
#
# q8  "反标准化(标准化(a)) ≈ a"这项检查通过了，能证明什么？
#     A. 标签和观测一定是对齐的           B. 统计量一定来自训练集
#     C. 策略一定能完成任务
#     D. 只能证明标准化与还原的参数互逆；抓不到标签错位、也抓不到统计量来源错误，这些要另外检查
QUIZ_OVERFIT = {"q1": None, "q2": None, "q3": None, "q4": None, "q5": None, "q6": None, "q7": None, "q8": None}
