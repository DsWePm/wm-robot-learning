"""让联合生成主模型读取冻结判断器的持物分数和确定标记；新增投影零初始化以兼容9000次基线。"""

import torch
from torch import nn

from instruction import InstructionFeatures
from joint_transformer import GoalConditionedJointTransformer, JointHistory
from route_one_subgoals import HISTORY_FRAMES
from world_model import N_CELLS


class HoldingConditionedJointTransformer(GoalConditionedJointTransformer):
    """保留目标、步数与联合生成头，把两维真实持物观测加到原机械臂状态令牌。"""

    def __init__(self, **model):
        """建立两维到原主干宽度的投影，其余结构与原路线一一致，新增768参数初始贡献为零。"""
        super().__init__(**model)
        self.holding_projection = nn.Linear(2, model["width"])
        nn.init.zeros_(self.holding_projection.weight)
        nn.init.zeros_(self.holding_projection.bias)

    def load_baseline_state(self, state):
        """装入原9000次参数，仅允许新增持物投影缺失，不容许其他层漏装或误装。"""
        result = self.load_state_dict(state, strict=False)
        expected = {"holding_projection.weight", "holding_projection.bias"}
        if set(result.missing_keys) != expected or result.unexpected_keys:
            raise ValueError(f"原模型参数未正确接续：{result}")
        return result

    def encode_history(
        self, *, visual, robot_state, executed_actions, valid, instruction,
        holding_history, validate_values=True,
    ):
        """把每个真实历史帧的[p,确定标记]加入对应状态令牌，不读取未来持物标签或传播梯度到判断器。"""
        if (valid.shape != visual.shape[:2] or valid.dtype != torch.bool
                or visual.size(1) != HISTORY_FRAMES
                or holding_history.shape != (*valid.shape, 2)):
            raise ValueError("主模型需要八帧对齐的持物分数／确定标记。")
        if validate_values:
            if not valid[:, -1].all() or not torch.isfinite(holding_history).all():
                raise ValueError("当前真实帧须有效，持物观测须为有限值。")
            if ((holding_history[..., 0] < 0) | (holding_history[..., 0] > 1)).any():
                raise ValueError("持物分数应在0至1之间。")
            if ((holding_history[..., 1] != 0) & (holding_history[..., 1] != 1)).any():
                raise ValueError("是否确定必须明确编码为0或1。")
        holding = holding_history.detach().masked_fill(~valid[..., None], 0)
        previous_actions = torch.cat((torch.zeros_like(executed_actions[:, :1]), executed_actions), dim=1)
        previous_valid = torch.cat((torch.zeros_like(valid[:, :1]), valid[:, :-1] & valid[:, 1:]), dim=1)
        visual_tokens = self.image_projection(visual) + self.cell_position.weight
        # 保留原每帧16视觉＋1状态＋1前动作布局，使目标头位置与旧权重完全兼容。
        state_token = (self.state_projection(robot_state) + self.holding_projection(holding)).unsqueeze(2)
        action_token = self.action_projection(previous_actions).unsqueeze(2)
        sequence = torch.cat((visual_tokens, state_token, action_token), dim=2)
        sequence = sequence + self.history_position.weight[None, :, None]
        token_valid = torch.cat(
            (valid[..., None].expand(-1, -1, N_CELLS+1), previous_valid[..., None]), dim=2).flatten(1)
        history = self.transformer(sequence.flatten(1, 2), instruction, sequence_padding=~token_valid,
                                   validate_values=validate_values)
        return JointHistory(history, token_valid, instruction)

    def encode_observation_batch(self, batch, *, validate_values=True):
        """将训练批次中的因果持物历史接入同一入口；原目标、长度和联合流损失保持不变。"""
        return self.encode_history(
            visual=batch["history_features"], robot_state=batch["history_states"],
            executed_actions=batch["history_actions"], valid=batch["history_mask"],
            instruction=InstructionFeatures(batch["instruction_tokens"], batch["instruction_mask"]),
            holding_history=batch["holding_history"], validate_values=validate_values,
        )
