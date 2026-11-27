"""定义历史单步行为克隆策略、观测与动作标准化、监督损失及推理接口。

观测 obs = 拼接 [z_t（冻结 ResNet18 的 512 维视觉特征，可多个相机）, s_t（8 维机器人状态）]，先按训练集统计量标准化；
  策略 = MLP：obs → Linear → ReLU → Linear → ReLU → Linear → 7 维"标准化后的动作"；
  动作 7 维 = 前 6 维连续的末端增量（要标准化） + 第 7 维夹爪开关（±1，原样不标准化）。

行为克隆 = 把"人在这个观测下做了什么动作"当成标签，用监督学习去拟合。它不会在仿真里试错，所以训练得再好也不等于任务成功
（训练拟合 ≠ 闭环成功率，见 d3-h3）。

这个文件只放"模型、标准化、损失、推理"；数据读取、训练循环、checkpoint 在 train_bc.py。"""
import torch
from torch import nn
from torch.nn import functional as F

ACTION_DIM = 7
N_CONT = 6          # 动作前 6 维是连续量；第 7 维（下标 6）是夹爪开关 ±1
GRIPPER_DIM = 6


class BCPolicy(nn.Module):
    """obs(input_dim) → [Linear → ReLU] × n_hidden_layers → Linear → 7 维标准化动作。默认两个隐藏层、每层 256。"""

    def __init__(self, input_dim, hidden=256, n_hidden_layers=2, action_dim=ACTION_DIM):
        """按输入维度、隐藏宽度和层数构造单步动作回归网络。"""
        super().__init__()
        assert hidden <= 256, "路线图限制 hidden ≤ 256"
        layers, d = [], input_dim
        for _ in range(n_hidden_layers):
            layers += [nn.Linear(d, hidden), nn.ReLU()]
            d = hidden
        layers.append(nn.Linear(d, action_dim))
        self.net = nn.Sequential(*layers)
        self.input_dim, self.action_dim = input_dim, action_dim

    def forward(self, obs):
        """将标准化观测送入多层感知机，返回各动作维的回归值。"""
        return self.net(obs)


def bc_loss(pred, target, grip_weight=1.0):
    """连续 6 维与夹爪分开算 MSE，再加权相加。返回 (总损失, 分项字典)。

    为什么分开：前 6 维是标准化后的连续量，夹爪是 ±1 的开关，量级和性质不同；分开记录才能看出到底哪一部分学得差。
    """
    cont = F.mse_loss(pred[:, :N_CONT], target[:, :N_CONT])
    grip = F.mse_loss(pred[:, GRIPPER_DIM], target[:, GRIPPER_DIM])
    total = cont + grip_weight * grip
    return total, {"loss_cont": cont.detach(), "loss_grip": grip.detach()}


class Normalizer:
    """观测与动作的标准化：x_norm = (x - mean) / scale；还原 x = x_norm * scale + mean。

    scale = 训练集标准差 + eps（防零方差）；夹爪动作那一维 mean=0、scale=1，即原样不变，所以动作的标准化与还原严格互逆。
    观测向量的排布：[各相机的 z（每个 512 维） …, 状态 s（8 维）]。
    """

    def __init__(self, obs_mean, obs_scale, act_mean, act_scale):
        """保存观测和动作的均值、缩放系数，并转换成浮点张量。"""
        self.obs_mean, self.obs_scale = torch.as_tensor(obs_mean, dtype=torch.float32), torch.as_tensor(obs_scale, dtype=torch.float32)
        self.act_mean, self.act_scale = torch.as_tensor(act_mean, dtype=torch.float32), torch.as_tensor(act_scale, dtype=torch.float32)

    @classmethod
    def from_train_stats(cls, z_mean, z_std, s_mean, s_std, a_mean, a_std, eps=1e-6):
        """由训练分区统计量构造标准化器；夹爪维保持原始的正负一语义。"""
        obs_mean = torch.as_tensor([*z_mean, *s_mean], dtype=torch.float64)
        obs_scale = torch.as_tensor([*z_std, *s_std], dtype=torch.float64) + eps
        act_mean, act_scale = torch.as_tensor(a_mean, dtype=torch.float64).clone(), torch.as_tensor(a_std, dtype=torch.float64) + eps
        act_mean[GRIPPER_DIM], act_scale[GRIPPER_DIM] = 0.0, 1.0            # 夹爪开关原样
        return cls(obs_mean, obs_scale, act_mean, act_scale)

    def norm_obs(self, obs):
        """按训练均值与尺度标准化观测，并与输入张量保持相同设备。"""
        return (obs - self.obs_mean.to(obs.device)) / self.obs_scale.to(obs.device)

    def norm_action(self, a):
        """把原始动作转换为训练回归目标，夹爪维使用预设的恒等缩放。"""
        return (a - self.act_mean.to(a.device)) / self.act_scale.to(a.device)

    def denorm_action(self, y):
        """把预测的标准化动作还原为环境接受的控制量。"""
        return y * self.act_scale.to(y.device) + self.act_mean.to(y.device)

    def state_dict(self):
        """复制标准化张量为可保存的字典，避免后续修改影响已取出的状态。"""
        return {"obs_mean": self.obs_mean.clone(), "obs_scale": self.obs_scale.clone(), "act_mean": self.act_mean.clone(), "act_scale": self.act_scale.clone()}

    @classmethod
    def from_state_dict(cls, d):
        """从权重文件保存的四组统计量恢复标准化器。"""
        return cls(d["obs_mean"], d["obs_scale"], d["act_mean"], d["act_scale"])


@torch.no_grad()
def predict_action(model, normalizer, obs_raw, clip=True):
    """推理：原始观测 (B, input_dim) → 原始单位的动作 (B, 7)。

    步骤：标准化观测 → 网络 → 还原动作单位 → 裁剪到 [-1, 1]（环境接受的范围）。夹爪那一维这里不取符号，保留连续值，
    如何把它变成开/合由后面的任务决定。调用时模型会被切到 eval 模式。
    """
    was_training = model.training
    model.eval()
    a = normalizer.denorm_action(model(normalizer.norm_obs(obs_raw)))
    model.train(was_training)
    return a.clamp(-1.0, 1.0) if clip else a
