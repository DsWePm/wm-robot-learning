"""d3-h2 配套练习：行为克隆（BC）策略的核心写法，拆成 9 道代码小题 + 1 组选择题。

先读笔记：notes/d3-h2-bc-policy.md（BC 是什么、网络与损失、标准化、训练步、checkpoint、容易出错的地方、面试问答）。

怎么做
  1. 从 C01 往下做。把函数里的 `raise NotImplementedError` 删掉，换成你的实现。
     每题的"背景、例子、提示"都在函数说明里。用 torch，在 CPU 上几秒钟就能跑完。
  2. 每做完一题就检查一次（在 VS Code 的 WSL 终端里）：
         cd ~/Job/wm-robot-lab
         bash scripts/run.sh python ~/Job/learning/exercises/check_bc_basics.py        # 检查全部，没做的显示"尚未做"
         bash scripts/run.sh python ~/Job/learning/exercises/check_bc_basics.py 5 7    # 只检查 C05、C07
     检查器会告诉你哪一项没过，以及往哪个方向改；它专门用"容易写错"的情形来测。
  3. 实在做不出，先把提示再读一遍、自己在终端里试几行；还是不行再看 bc_basics_answers.py。

这些题分别在练什么（括号里是它在真实代码里的位置，文件在 learning/src/bc_policy.py 和 train_bc.py）
  C01-C02  MLP 的参数个数公式；用 nn.Sequential 搭 MLP            （BCPolicy）
  C03      连续动作与夹爪分开算的损失                              （bc_loss）
  C04      动作标准化：夹爪那一维原样不动                           （Normalizer.from_train_stats）
  C05      一次训练更新：清梯度、反向、裁剪、更新                   （train_step）
  C06      评估：eval 模式、不记梯度、按样本数加权                  （evaluate）
  C07      checkpoint 的保存与重载（含优化器；保存、重载各一个函数）  （save_checkpoint / load_checkpoint）
  C08      固定种子、可复现的 DataLoader                            （make_loader）
  C09      推理：标准化 → 网络 → 还原 → 裁剪                        （predict_action）
  C10      10 道选择题：最容易判断错的地方
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def c01_mlp_param_count(input_dim, hidden, n_hidden_layers, out_dim):
    """【C01 参数个数】一个 MLP：input_dim → [Linear(→hidden), ReLU] × n_hidden_layers → Linear(→out_dim)。返回它的参数总个数（Python int）。

    背景：一个 Linear(a → b) 有 a*b 个权重和 b 个偏置，共 a*b + b 个参数。ReLU 没有参数。n_hidden_layers=0 时就是一个单独的 Linear(input_dim → out_dim)。
    例子：input_dim=520, hidden=256, n_hidden_layers=2, out_dim=7 → (520*256+256) + (256*256+256) + (256*7+7) = 200967。
    提示：用一个循环，逐层累加；别忘了每层的偏置。
    """
    raise NotImplementedError


def c02_build_mlp(input_dim, hidden, n_hidden_layers, out_dim):
    """【C02 搭 MLP】返回 nn.Sequential：[Linear(→hidden), ReLU] 重复 n_hidden_layers 次，最后接一个 Linear(→out_dim)。最后一层后面不加 ReLU。

    背景：策略的输出是动作（连续数值），最后一层不能再过 ReLU，否则输出永远 ≥ 0，负的动作学不出来。
    例子：n_hidden_layers=2 → 依次是 Linear, ReLU, Linear, ReLU, Linear 共 5 个模块；n_hidden_layers=0 → 只有 1 个 Linear。
    提示：先用一个列表 layers 收集各层，最后 nn.Sequential(*layers)。
    """
    raise NotImplementedError


def c03_bc_loss(pred, target, grip_weight=1.0):
    """【C03 连续动作与夹爪分开的损失】pred、target 形状 (B, 7)：前 6 维是连续动作，第 7 维（下标 6）是夹爪开关。
    返回三个张量 (total, cont, grip)：
        cont  = 前 6 维的均方误差（对 B×6 个数取平均，用 F.mse_loss）
        grip  = 第 7 维的均方误差
        total = cont + grip_weight * grip
    total 要能反向传播（带梯度）。

    背景：连续动作和夹爪的量级与性质不同；分开记录，才看得出到底哪一部分学得差。
    陷阱：F.mse_loss(pred, target) 会把 7 维混在一起平均，夹爪只占 1/7，既没有权重控制，也看不到分项。
    """
    raise NotImplementedError


def c04_action_scaling(mean, std, eps, gripper_dim):
    """【C04 动作标准化的参数】mean、std 是长度 7 的训练集动作均值和标准差（列表或数组）。
    返回 (act_mean, act_scale)，两个长度 7 的 float64 numpy 数组，用于 标准化：(a - act_mean) / act_scale，还原：y * act_scale + act_mean：
        其他维度：act_mean = mean，act_scale = std + eps
        夹爪维度（下标 gripper_dim）：act_mean = 0，act_scale = 1（原样，不标准化）

    背景：夹爪是 ±1 的开关，不是连续量，标准化没有意义；让它的均值取 0、尺度取 1，标准化和还原就对它"什么都不做"，仍然严格互逆。
    提示：先 np.array(mean, dtype=float).copy()，再对夹爪那一维单独赋值；别改动传入的 mean、std。
    """
    raise NotImplementedError


def c05_train_step(model, opt, x, y, max_norm):
    """【C05 一次训练更新】用 loss = F.mse_loss(model(x), y)，完成一次参数更新。返回 (loss, grad_norm)，都是 Python 浮点数：
        loss      = 本次的损失值
        grad_norm = 梯度裁剪之前的总梯度范数
    步骤的顺序很重要：model.train() → 前向算 loss → opt.zero_grad(set_to_none=True) → loss.backward() → 梯度裁剪 → opt.step()。

    背景：zero_grad 忘了写，梯度会一次次累加；裁剪必须在 step 之前；torch.nn.utils.clip_grad_norm_(参数, max_norm) 会就地裁剪，
          并且**返回裁剪之前**的总范数——记录它能看出梯度是否爆炸。
    提示：float(loss.detach()) 取标量，避免对带计算图的张量直接 float。
    """
    raise NotImplementedError


def c06_evaluate(model, batches):
    """【C06 评估】batches 是 [(x, y), ...] 的列表（各批大小可以不同）。返回整个数据集上的平均 MSE（Python 浮点数，用 F.mse_loss(model(x), y)）。
    要求：评估时模型处于 eval 模式、不记录梯度；平均要**按样本数加权**（每批的损失 × 该批样本数，加起来再除以总样本数）。

    背景：最后一批往往比较小；如果直接把各批的平均损失再平均，小批的权重会被夸大。eval 模式让 BatchNorm/Dropout 这类层按推理方式工作。
    提示：model.eval()；with torch.no_grad():；total += float(loss) * x.shape[0]；n += x.shape[0]。
    """
    raise NotImplementedError


def c07_save_checkpoint(path, model, opt, step, config):
    """【C07 保存 checkpoint】用 torch.save 把一个字典存到 path，字典有这些键：
        "model": model.state_dict()，"optimizer": opt.state_dict()，"step": 整数，"config": config（普通字典），
        "torch_version": 一个**普通字符串**（str(torch.__version__)）。
    背景：保存优化器状态是为了续训时 Adam 的动量等不丢；保存 step 和 config 是为了知道它是怎么来的。
    陷阱：torch.__version__ 的类型不是普通 str（是 str 的子类 TorchVersion），直接存进去，之后用 weights_only=True 加载会报
          "Unsupported global: torch.torch_version.TorchVersion"。要先 str(...) 转成普通字符串。
    """
    raise NotImplementedError


def c07_load_checkpoint(path, model, opt):
    """【C07 重载 checkpoint（接着上一题）】用 torch.load(path, weights_only=True) 读取 c07_save_checkpoint 存的文件，
    把里面的权重恢复到 model、把优化器状态恢复到 opt，返回保存时的 step（Python int）。

    背景：重载后要能"接着训练"，而且结果和从来没有中断过一样——这要求优化器状态（Adam 的动量等）也被恢复。
    提示：model.load_state_dict(ck["model"])；opt.load_state_dict(ck["optimizer"])。
    """
    raise NotImplementedError


def c08_seeded_loader(X, Y, batch_size, seed):
    """【C08 可复现的 DataLoader】X、Y 是张量（第 0 维是样本数）。返回 DataLoader：每个 epoch 随机打乱，保留最后不满的一批，
    并且**打乱的顺序只由 seed 决定**——同一个 seed 得到同样的顺序，不受全局 torch.manual_seed 影响。

    背景：全局随机种子容易被别的代码改动；给 DataLoader 传一个专属的 torch.Generator 并 manual_seed(seed)，顺序才稳定可复现。
    提示：g = torch.Generator(); g.manual_seed(seed)；DataLoader(TensorDataset(X, Y), batch_size=..., shuffle=True, generator=g)。
    """
    raise NotImplementedError


def c09_predict_action(model, obs, obs_mean, obs_scale, act_mean, act_scale):
    """【C09 推理】obs 形状 (B, D) 的原始观测；obs_mean、obs_scale 形状 (D,)；act_mean、act_scale 形状 (A,)。返回原始单位的动作 (B, A)：
        1. 标准化观测：(obs - obs_mean) / obs_scale
        2. 过网络（eval 模式、不记录梯度）
        3. 还原动作单位：y * act_scale + act_mean
        4. 裁剪到 [-1, 1]
    函数结束时，模型的 training 状态要恢复成调用前的样子；不要改动 obs。

    背景：训练时网络看到的是标准化后的观测、预测标准化后的动作；上线推理时要走完整的"标准化→预测→还原→裁剪"。
    提示：was = model.training；model.eval()；with torch.no_grad():；最后 model.train(was)。
    """
    raise NotImplementedError


# ============================================================ 选择题：最容易判断错的地方
# 把 A、B、C 或 D 填进下面字典（字符串，如 "B"）。检查器答对了会解释为什么，答错了给一个思考方向。
# 题目：
#
# q1  行为克隆的训练损失已经很低了，能说机器人能完成任务吗？
#     A. 能，损失低就是学会了       B. 能，只要再训练久一点       C. 只要验证损失也低，就一定能
#     D. 不能：训练拟合只说明它在示教数据的观测上拟合得好；上线后一点小误差会把机器人带到示教里没见过的状态，误差会越滚越大（分布偏移／复合误差），所以必须闭环评测
#
# q2  为什么动作的夹爪那一维不做标准化？
#     A. 夹爪是 ±1 的开关量，不是连续量，标准化没有意义；让它的均值取 0、尺度取 1，标准化与还原对它就是"什么都不做"
#     B. 为了省事      C. 因为夹爪的标准差是 0      D. 因为夹爪不参与损失
#
# q3  checkpoint 里为什么要保存优化器状态，而不只是模型权重？
#     A. 为了让文件更大
#     B. 没有必要，只要权重就够了
#     C. 优化器（如 Adam）内部有动量等状态；续训时如果不恢复，训练轨迹就和不中断时不同
#     D. 为了加快加载
#
# q4  训练日志里的"梯度范数"，应该记录裁剪之前的还是之后的？
#     A. 之后的      B. 都一样
#     C. 之前的：它才能反映真实的梯度大小，看出梯度是否爆炸；裁剪之后的数永远不会超过上限，看不出问题
#     D. 不需要记录
#
# q5  评估函数里为什么要 model.eval() 和 torch.no_grad()？
#     A. eval 让 BatchNorm、Dropout 等层按推理方式工作；no_grad 不记录计算图，省显存也更快；两个管的事不同，不能互相替代
#     B. 为了让损失更低      C. 只是习惯      D. 两者其实是一回事
#
# q6  torch.load(path, weights_only=True) 报 "Unsupported global: ..."，最可能的原因是？
#     A. 文件损坏了      B. 显卡不够      C. torch 版本太新就一定会这样
#     D. 文件里存了非基础类型的对象（例如 torch.__version__ 这种 str 的子类、numpy 数组、自定义类），weights_only 只允许张量和基础类型
#
# q7  评估时，为什么要"按样本数加权"来平均各批的损失？
#     A. 没有区别
#     B. 最后一批往往较小，直接平均各批的平均值会夸大小批的权重，得到的不是整个数据集上的平均损失
#     C. 因为损失必须是整数
#     D. 速度更快
#
# q8  同一个观测下，示教者有时从左边绕、有时从右边绕。用 MSE 训练的策略可能会怎样？
#     A. 倾向于输出两种动作的平均（直接往中间走），可能撞上障碍；这是 MSE 行为克隆处理多种合理做法（多峰）时的已知弱点
#     B. 学会随机选一边      C. 两种做法都学得很好      D. 训练会报错
#
# q9  训练样本里，观测 (z_t, s_t) 应该配哪一步的动作做标签？
#     A. a_{t+1}     B. a_t（同一行）     C. a_{t-1}     D. 随便，反正都差不多
#
# q10 固定随机种子之后，能保证什么、不能保证什么？
#     A. 能保证任何机器、任何版本、CPU 或 GPU 上的结果都逐位相同
#     B. 什么也保证不了
#     C. 只保证初始化相同
#     D. 在同一台机器、同一套软件版本下通常可复现（我们在 CPU 上验证了第一次更新的损失与梯度范数完全相同）；跨机器、跨版本、GPU 上某些算子则不保证
QUIZ_BC = {"q1": None, "q2": None, "q3": None, "q4": None, "q5": None, "q6": None, "q7": None, "q8": None, "q9": None, "q10": None}
