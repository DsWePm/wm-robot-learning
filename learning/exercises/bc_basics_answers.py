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
    total, d = 0, input_dim
    for _ in range(n_hidden_layers):
        total += d * hidden + hidden                      # Linear(d → hidden)：权重 d*hidden + 偏置 hidden
        d = hidden
    total += d * out_dim + out_dim                         # 最后一层
    return int(total)


def c02_build_mlp(input_dim, hidden, n_hidden_layers, out_dim):
    layers, d = [], input_dim
    for _ in range(n_hidden_layers):
        layers += [nn.Linear(d, hidden), nn.ReLU()]       # 隐藏层后面接 ReLU
        d = hidden
    layers.append(nn.Linear(d, out_dim))                   # 输出层后面不接 ReLU
    return nn.Sequential(*layers)


def c03_bc_loss(pred, target, grip_weight=1.0):
    cont = F.mse_loss(pred[:, :6], target[:, :6])          # 前 6 维连续动作
    grip = F.mse_loss(pred[:, 6], target[:, 6])            # 第 7 维夹爪
    return cont + grip_weight * grip, cont, grip


def c04_action_scaling(mean, std, eps, gripper_dim):
    act_mean = np.array(mean, dtype=np.float64).copy()
    act_scale = np.array(std, dtype=np.float64) + eps
    act_mean[gripper_dim], act_scale[gripper_dim] = 0.0, 1.0   # 夹爪原样：标准化与还原对它什么都不做
    return act_mean, act_scale


def c05_train_step(model, opt, x, y, max_norm):
    model.train()
    loss = F.mse_loss(model(x), y)
    opt.zero_grad(set_to_none=True)                        # 清掉上一次的梯度，否则会累加
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)   # 返回的是裁剪之前的总范数
    opt.step()
    return float(loss.detach()), float(grad_norm)


def c06_evaluate(model, batches):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in batches:
            total += float(F.mse_loss(model(x), y)) * x.shape[0]   # 乘以本批样本数，按样本加权
            n += x.shape[0]
    return total / n


def c07_save_checkpoint(path, model, opt, step, config):
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": int(step), "config": config,
                "torch_version": str(torch.__version__)}, path)   # str(...)：TorchVersion 不能被 weights_only 加载


def c07_load_checkpoint(path, model, opt):
    ck = torch.load(path, weights_only=True)               # 只允许张量和基础类型，更安全
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])                   # 优化器状态也要恢复，续训才和不中断一致
    return int(ck["step"])


def c08_seeded_loader(X, Y, batch_size, seed):
    g = torch.Generator()
    g.manual_seed(seed)                                    # 专属的生成器：顺序只由 seed 决定
    return DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=True, generator=g, drop_last=False)


def c09_predict_action(model, obs, obs_mean, obs_scale, act_mean, act_scale):
    was_training = model.training
    model.eval()
    with torch.no_grad():
        y = model((obs - obs_mean) / obs_scale)
        a = y * act_scale + act_mean
    model.train(was_training)                              # 恢复调用前的模式
    return a.clamp(-1.0, 1.0)


QUIZ_BC = {"q1": "D", "q2": "A", "q3": "C", "q4": "C", "q5": "A", "q6": "D", "q7": "B", "q8": "A", "q9": "B", "q10": "D"}
