"""定义独立持物判断器的观测接口和冻结保护，不构建判断网络或选择尚未确认的标签与置信门槛。"""

from enum import Enum
from typing import NamedTuple

import torch

from route_one_subgoals import HISTORY_FRAMES
from world_model import N_CELLS, F_DIM, S_DIM, A_DIM


class HoldingState(str, Enum):
    """对外约定的持物判断结果；证据不足不能作为仍拿着或已经失去的确认。"""

    HELD = "held"
    NOT_HELD = "not_held"
    INSUFFICIENT = "insufficient_evidence"


class HoldingObservation(NamedTuple):
    """只含已实际观测的冻结相机特征、机械臂／手指、过去动作和历史有效掩码。"""

    visual_history: torch.Tensor
    robot_history: torch.Tensor
    executed_actions: torch.Tensor
    history_valid: torch.Tensor


def freeze_reused_models(*models):
    """冻结复用模型的全部参数并置为评估模式；不会加载权重、建优化器或更新模型。"""
    for model in models:
        model.eval()
        model.requires_grad_(False)


def prepare_holding_observation(*, history_features, history_states, history_actions, history_mask):
    """按现有八帧接口检查输入并切断梯度，拒绝未来目标、动作或物体真值等额外参数。

    视觉为B×8×16×128，机械臂含现有8维观测，过去7条动作为7维。
    掩码沿用真实观测的有效位置；网络结构和证据不足的门槛由后续已批准方案决定。
    """
    if history_features.ndim != 4:
        raise ValueError("相机历史必须为批次、时间、空间格、特征四维。")
    batch = history_features.shape[0]
    expected = [
        (history_features, (batch, HISTORY_FRAMES, N_CELLS, F_DIM)),
        (history_states, (batch, HISTORY_FRAMES, S_DIM)),
        (history_actions, (batch, HISTORY_FRAMES - 1, A_DIM)),
        (history_mask, (batch, HISTORY_FRAMES)),
    ]
    if any(tuple(value.shape) != shape for value, shape in expected):
        raise ValueError("持物判断器只接受现有八帧真实历史及对齐的七条过去动作。")
    if len({value.device for value, _ in expected}) != 1:
        raise ValueError("观测与有效掩码必须在同一个设备。")
    if history_mask.dtype != torch.bool or not history_mask[:, -1].all():
        raise ValueError("有效掩码必须为布尔值，当前帧必须实际存在。")
    if not all(value.is_floating_point() and torch.isfinite(value).all()
               for value in (history_features, history_states, history_actions)):
        raise ValueError("相机、机械臂及过去动作必须为有限浮点观测。")
    return HoldingObservation(
        history_features.detach(), history_states.detach(),
        history_actions.detach(), history_mask.detach(),
    )
