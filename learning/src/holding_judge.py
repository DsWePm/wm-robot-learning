"""独立持物判断网络：只读冻结的真实观测历史，预测持物分数，不接触仿真真值或控制动作。"""

import torch
from torch import nn

from holding_observation import HoldingObservation, HoldingState


class HoldingJudge(nn.Module):
    """共享空间压缩＋掩码单向GRU，八帧窗口间不传递隐藏状态。"""

    def __init__(self, projection_width=32, hidden_width=64, classifier_width=32, dropout=0.1):
        """建立已批准的120289参数小网络；视觉编码器和主生成模型不属于本网络。"""
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(128, projection_width), nn.ReLU())
        self.gru = nn.GRU(16 * projection_width + 8 + 7 + 1, hidden_width, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_width, classifier_width), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(classifier_width, 1))

    def aligned_inputs(self, observation: HoldingObservation):
        """将转移a[t−1]对齐到观测t；窗口最早帧无上一动作，补齐帧也无上一动作。"""
        visual, robot, actions, valid = observation
        projected = self.projection(visual).flatten(start_dim=2)
        available = valid[:, 1:] & valid[:, :-1]
        previous = torch.cat((torch.zeros_like(actions[:, :1]), actions * available[..., None]), dim=1)
        action_valid = torch.cat((torch.zeros_like(valid[:, :1]), available), dim=1)
        return torch.cat((projected, robot, previous, action_valid[..., None].to(robot.dtype)), dim=-1)

    def forward(self, observation: HoldingObservation):
        """返回当前帧logit；无效帧即使带非零填充值也不更新循环状态。"""
        inputs = self.aligned_inputs(observation)
        hidden = inputs.new_zeros(1, len(inputs), self.gru.hidden_size)
        for step in range(inputs.shape[1]):
            _, updated = self.gru(inputs[:, step:step + 1], hidden)
            hidden = torch.where(observation.history_valid[:, step][None, :, None], updated, hidden)
        return self.classifier(hidden[0]).squeeze(-1)


def classify_scores(probabilities, *, lower, upper):
    """按显式提供的双门槛产生三种外部结果；不内置或默认选择尚未批准的部署门槛。"""
    if not 0 <= lower < upper <= 1:
        raise ValueError("持物分数门槛必须满足0≤下限<上限≤1。")
    return [HoldingState.NOT_HELD if p <= lower else HoldingState.HELD if p >= upper
            else HoldingState.INSUFFICIENT for p in probabilities]
