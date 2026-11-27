"""bc_basics.py 的参考答案。先自己做，再来对照。

检查参考答案本身是否正确：
    bash scripts/run.sh python ~/Job/learning/exercises/check_bc_basics.py --file ~/Job/learning/exercises/bc_basics_answers.py
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset


def c01_mlp_param_count(input_dim, hidden, n_hidden_layers, out_dim):
    """参考实现：一个 MLP：input_dim → [Linear(→hidden), ReLU] × n_hidden_layers → Linear(→out_dim)。返回它的参数总个数（Python int）。"""
    total, d = 0, input_dim
    for _ in range(n_hidden_layers):
        total += d * hidden + hidden                      # Linear(d → hidden)：权重 d*hidden + 偏置 hidden
        d = hidden
    total += d * out_dim + out_dim                         # 最后一层
    return int(total)


def c02_build_mlp(input_dim, hidden, n_hidden_layers, out_dim):
    """参考实现：返回 nn.Sequential：[Linear(→hidden), ReLU] 重复 n_hidden_layers 次，最后接一个 Linear(→out_dim)。最后一层后面不加 ReLU。"""
    layers, d = [], input_dim
    for _ in range(n_hidden_layers):
        layers += [nn.Linear(d, hidden), nn.ReLU()]       # 隐藏层后面接 ReLU
        d = hidden
    layers.append(nn.Linear(d, out_dim))                   # 输出层后面不接 ReLU
    return nn.Sequential(*layers)


def c03_bc_loss(pred, target, grip_weight=1.0):
    """参考实现：pred、target 形状 (B, 7)：前 6 维是连续动作，第 7 维（下标 6）是夹爪开关。
    返回三个张量 (total, cont, grip)：
        cont  = 前 6 维的均方误差（对 B×6 个数取平均，用 F.mse_loss）
        grip  = 第 7 维的均方误差
        total = cont + grip_weight * grip
    total 要能反向传播（带梯度）。"""
    cont = F.mse_loss(pred[:, :6], target[:, :6])          # 前 6 维连续动作
    grip = F.mse_loss(pred[:, 6], target[:, 6])            # 第 7 维夹爪
    return cont + grip_weight * grip, cont, grip


def c04_action_scaling(mean, std, eps, gripper_dim):
    """参考实现：mean、std 是长度 7 的训练集动作均值和标准差（列表或数组）。
    返回 (act_mean, act_scale)，两个长度 7 的 float64 numpy 数组，用于 标准化：(a - act_mean) / act_scale，还原：y * act_scale + act_mean：
        其他维度：act_mean = mean，act_scale = std + eps
        夹爪维度（下标 gripper_dim）：act_mean = 0，act_scale = 1（原样，不标准化）"""
    act_mean = np.array(mean, dtype=np.float64).copy()
    act_scale = np.array(std, dtype=np.float64) + eps
    act_mean[gripper_dim], act_scale[gripper_dim] = 0.0, 1.0   # 夹爪原样：标准化与还原对它什么都不做
    return act_mean, act_scale


def c05_train_step(model, opt, x, y, max_norm):
    """参考实现：用 loss = F.mse_loss(model(x), y)，完成一次参数更新。返回 (loss, grad_norm)，都是 Python 浮点数：
        loss      = 本次的损失值
        grad_norm = 梯度裁剪之前的总梯度范数
    步骤的顺序很重要：model.train() → 前向算 loss → opt.zero_grad(set_to_none=True) → loss.backward() → 梯度裁剪 → opt.step()。"""
    model.train()
    loss = F.mse_loss(model(x), y)
    opt.zero_grad(set_to_none=True)                        # 清掉上一次的梯度，否则会累加
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)   # 返回的是裁剪之前的总范数
    opt.step()
    return float(loss.detach()), float(grad_norm)


def c06_evaluate(model, batches):
    """参考实现：batches 是 [(x, y), ...] 的列表（各批大小可以不同）。返回整个数据集上的平均 MSE（Python 浮点数，用 F.mse_loss(model(x), y)）。
    要求：评估时模型处于 eval 模式、不记录梯度；平均要**按样本数加权**（每批的损失 × 该批样本数，加起来再除以总样本数）。"""
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in batches:
            total += float(F.mse_loss(model(x), y)) * x.shape[0]   # 乘以本批样本数，按样本加权
            n += x.shape[0]
    return total / n


def c07_save_checkpoint(path, model, opt, step, config):
    """参考实现：用 torch.save 把一个字典存到 path，字典有这些键：
        "model": model.state_dict()，"optimizer": opt.state_dict()，"step": 整数，"config": config（普通字典），
        "torch_version": 一个**普通字符串**（str(torch.__version__)）。
    背景：保存优化器状态是为了续训时 Adam 的动量等不丢；保存 step 和 config 是为了知道它是怎么来的。
    陷阱：torch.__version__ 的类型不是普通 str（是 str 的子类 TorchVersion），直接存进去，之后用 weights_only=True 加载会报
          "Unsupported global: torch.torch_version.TorchVersion"。要先 str(...) 转成普通字符串。"""
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": int(step), "config": config,
                "torch_version": str(torch.__version__)}, path)   # str(...)：TorchVersion 不能被 weights_only 加载


def c07_load_checkpoint(path, model, opt):
    """参考实现：用 torch.load(path, weights_only=True) 读取 c07_save_checkpoint 存的文件，
    把里面的权重恢复到 model、把优化器状态恢复到 opt，返回保存时的 step（Python int）。"""
    ck = torch.load(path, weights_only=True)               # 只允许张量和基础类型，更安全
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])                   # 优化器状态也要恢复，续训才和不中断一致
    return int(ck["step"])


def c08_seeded_loader(X, Y, batch_size, seed):
    """参考实现：X、Y 是张量（第 0 维是样本数）。返回 DataLoader：每个 epoch 随机打乱，保留最后不满的一批，
    并且**打乱的顺序只由 seed 决定**——同一个 seed 得到同样的顺序，不受全局 torch.manual_seed 影响。"""
    g = torch.Generator()
    g.manual_seed(seed)                                    # 专属的生成器：顺序只由 seed 决定
    return DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=True, generator=g, drop_last=False)


def c09_predict_action(model, obs, obs_mean, obs_scale, act_mean, act_scale):
    """参考实现：obs 形状 (B, D) 的原始观测；obs_mean、obs_scale 形状 (D,)；act_mean、act_scale 形状 (A,)。返回原始单位的动作 (B, A)：
        1. 标准化观测：(obs - obs_mean) / obs_scale
        2. 过网络（eval 模式、不记录梯度）
        3. 还原动作单位：y * act_scale + act_mean
        4. 裁剪到 [-1, 1]
    函数结束时，模型的 training 状态要恢复成调用前的样子；不要改动 obs。"""
    was_training = model.training
    model.eval()
    with torch.no_grad():
        y = model((obs - obs_mean) / obs_scale)
        a = y * act_scale + act_mean
    model.train(was_training)                              # 恢复调用前的模式
    return a.clamp(-1.0, 1.0)


QUIZ_BC = {"q1": "D", "q2": "A", "q3": "C", "q4": "C", "q5": "A", "q6": "D", "q7": "B", "q8": "A", "q9": "B", "q10": "D"}
