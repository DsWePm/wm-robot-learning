"""实现当前路线一的共享 Transformer，通过文本交叉注意力预测目标、步数和视觉动作联合流。"""

from typing import NamedTuple

import torch
from torch import Tensor, nn

from instruction import InstructionFeatures
from route_one_subgoals import HISTORY_FRAMES, MAX_CHUNK_STEPS
from world_model import A_DIM, F_DIM, N_CELLS, S_DIM


class JointInstructionTransformer(nn.Module):
    """共享注意力层，用交叉注意力读取任务指令。"""

    def __init__(self, *, width: int, layers: int, heads: int, text_width: int, dropout: float):
        """构造文本投影和共享注意力层，让视觉与动作序列通过交叉注意力读取指令。"""
        super().__init__()
        self.text_projection = nn.Linear(text_width, width)
        block = nn.TransformerDecoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=4 * width,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerDecoder(block, layers, norm=nn.LayerNorm(width))

    def forward(
        self,
        sequence: Tensor,
        instruction: InstructionFeatures,
        *,
        attention_mask: Tensor | None = None,
        sequence_padding: Tensor | None = None,
        validate_values: bool = True,
    ) -> Tensor:
        """校验词掩码和批次对应关系，使用文本作为交叉注意力上下文处理输入序列。"""
        if instruction.tokens.ndim != 3 or instruction.tokens.shape[:2] != instruction.mask.shape:
            raise ValueError("Each instruction needs a mask aligned to its word tokens.")
        if instruction.mask.dtype != torch.bool or instruction.tokens.size(0) != sequence.size(0):
            raise ValueError("Instruction context must include a boolean mask for each batch row.")
        if validate_values and not instruction.mask.any(dim=1).all():
            raise ValueError("Each example needs at least one valid instruction token.")
        text = self.text_projection(instruction.tokens)
        return self.blocks(
            sequence,
            text,
            tgt_mask=attention_mask,
            tgt_key_padding_mask=sequence_padding,
            memory_key_padding_mask=~instruction.mask,
        )

class JointHistory(NamedTuple):
    """已编码的真实历史、有效位置掩码和任务指令。"""
    tokens: Tensor
    valid: Tensor
    instruction: InstructionFeatures


class JointVelocity(NamedTuple):
    """同一次流预测的视觉速度、动作速度及有效控制步。"""
    visual: Tensor
    actions: Tensor
    valid_steps: Tensor


class SubgoalJointPrediction(NamedTuple):
    """监督前向传播返回的目标、步数类别和联合流预测。"""
    goal_features: Tensor
    step_logits: Tensor
    velocity: JointVelocity


class GoalConditionedJointTransformer(nn.Module):
    """当前路线一模型：由观测和指令预测目标、长度及视觉动作联合流。"""

    def __init__(self, *, width: int, layers: int, heads: int, text_width: int, dropout: float):
        """建立视觉、状态、动作投影和位置编码，以及目标、步数、联合流的输出层。"""
        super().__init__()
        self.transformer = JointInstructionTransformer(
            width=width, layers=layers, heads=heads, text_width=text_width, dropout=dropout,
        )
        self.image_projection = nn.Linear(F_DIM, width)
        self.state_projection = nn.Linear(S_DIM, width)
        self.action_projection = nn.Linear(A_DIM, width)
        self.cell_position = nn.Embedding(N_CELLS, width)
        self.history_position = nn.Embedding(HISTORY_FRAMES, width)
        self.future_position = nn.Embedding(MAX_CHUNK_STEPS, width)
        self.goal_head = nn.Linear(width, F_DIM)
        self.duration_query = nn.Parameter(torch.zeros(1, 1, width))
        self.step_head = nn.Linear(width, MAX_CHUNK_STEPS + 1)
        self.chunk_length = nn.Embedding(MAX_CHUNK_STEPS, width)
        self.flow_time = nn.Linear(1, width)
        self.visual_velocity = nn.Linear(width, F_DIM)
        self.action_velocity = nn.Linear(width, A_DIM)

    def encode_history(
        self, *, visual: Tensor, robot_state: Tensor, executed_actions: Tensor,
        valid: Tensor, instruction: InstructionFeatures, validate_values: bool = True,
    ) -> JointHistory:
        """编码八帧真实观测和此前已执行动作，保留时间与空间位置，并通过交叉注意力读取指令。"""
        if (
            valid.shape != visual.shape[:2] or valid.dtype != torch.bool
            or visual.size(1) != HISTORY_FRAMES
            or (validate_values and not valid[:, -1].all())
        ):
            raise ValueError("History needs eight frame positions and a valid current observation.")

        # 观测 t 之前实际执行的是 a[t-1]；a[t] 仍是未来监督，不能放入历史。
        previous_actions = torch.cat((torch.zeros_like(executed_actions[:, :1]), executed_actions), dim=1)
        previous_valid = torch.cat(
            (torch.zeros_like(valid[:, :1]), valid[:, :-1] & valid[:, 1:]), dim=1,
        )
        visual_tokens = self.image_projection(visual) + self.cell_position.weight
        state_token = self.state_projection(robot_state).unsqueeze(2)
        action_token = self.action_projection(previous_actions).unsqueeze(2)
        sequence = torch.cat((visual_tokens, state_token, action_token), dim=2)
        sequence = sequence + self.history_position.weight[None, :, None]
        token_valid = torch.cat(
            (valid[..., None].expand(-1, -1, N_CELLS + 1), previous_valid[..., None]), dim=2,
        ).flatten(1)
        history = self.transformer(sequence.flatten(1, 2), instruction, sequence_padding=~token_valid,
                                   validate_values=validate_values)
        return JointHistory(history, token_valid, instruction)

    def predict_goal(self, history: JointHistory) -> Tensor:
        """从当前观测对应的空间格子表示预测下一目标画面的特征，返回逐格子向量。"""
        current_observation = history.tokens[:, -(N_CELLS + 2):]
        return self.goal_head(current_observation[:, :N_CELLS])

    def predict_steps(self, history: JointHistory, goal_features: Tensor, *, validate_values: bool = True) -> Tensor:
        """结合历史和传入目标预测剩余步数类别；最后一类表示超过三十二步。"""
        goal = self.image_projection(goal_features) + self.cell_position.weight
        query = self.duration_query.expand(goal.size(0), -1, -1)
        condition = torch.cat((goal, query), dim=1)
        sequence = torch.cat((history.tokens, condition), dim=1)
        valid = torch.cat((history.valid, history.valid.new_ones(condition.shape[:2])), dim=1)
        hidden = self.transformer(sequence, history.instruction, sequence_padding=~valid,
                                  validate_values=validate_values)
        return self.step_head(hidden[:, -1])

    def predict_joint_velocity(
        self, history: JointHistory, *, goal_features: Tensor, chunk_steps: Tensor,
        future_visual_noisy: Tensor, future_actions_noisy: Tensor, flow_time: Tensor,
        validate_values: bool = True,
    ) -> JointVelocity:
        """在历史、目标、长度和流时间条件下，同时预测未来视觉与动作的流速度，屏蔽补齐步。"""
        batch_size, slots = future_visual_noisy.shape[:2]
        if (
            not 1 <= slots <= MAX_CHUNK_STEPS
            or chunk_steps.shape != (batch_size,) or chunk_steps.dtype != torch.long
            or (validate_values and ((chunk_steps < 1) | (chunk_steps > slots)).any())
        ):
            raise ValueError("Each chunk must request 1..32 steps within its available slots.")
        if flow_time.shape != (batch_size,) or future_actions_noisy.shape != (batch_size, slots, A_DIM):
            raise ValueError("Provide one flow time per example and one action per frame transition.")

        step_valid = torch.arange(slots, device=chunk_steps.device) < chunk_steps[:, None]
        visual = future_visual_noisy.masked_fill(~step_valid[..., None, None], 0)
        actions = future_actions_noisy.masked_fill(~step_valid[..., None], 0)
        visual_tokens = self.image_projection(visual) + self.cell_position.weight
        action_token = self.action_projection(actions).unsqueeze(2)
        future = torch.cat((visual_tokens, action_token), dim=2)
        future = future + self.future_position.weight[None, :slots, None]

        goal = self.image_projection(goal_features) + self.cell_position.weight
        length_and_time = torch.stack(
            (self.chunk_length(chunk_steps - 1), self.flow_time(flow_time[:, None])), dim=1,
        )
        condition = torch.cat((goal, length_and_time), dim=1)
        sequence = torch.cat((history.tokens, condition, future.flatten(1, 2)), dim=1)
        valid = torch.cat(
            (history.valid, history.valid.new_ones(condition.shape[:2]),
             step_valid.repeat_interleave(N_CELLS + 1, dim=1)), dim=1,
        )

        hidden = self.transformer(sequence, history.instruction, sequence_padding=~valid,
                                  validate_values=validate_values)
        future_hidden = hidden[:, -slots * (N_CELLS + 1):].reshape(batch_size, slots, N_CELLS + 1, -1)
        return JointVelocity(
            self.visual_velocity(future_hidden[:, :, :N_CELLS]).masked_fill(~step_valid[..., None, None], 0),
            self.action_velocity(future_hidden[:, :, N_CELLS]).masked_fill(~step_valid[..., None], 0),
            step_valid,
        )

    def encode_observation_batch(
        self, batch: dict[str, Tensor], *, validate_values: bool = True,
    ) -> JointHistory:
        """把训练或评估批次中的真实历史、动作、指令和掩码接到统一的历史编码接口。"""
        return self.encode_history(
            visual=batch["history_features"],
            robot_state=batch["history_states"],
            executed_actions=batch["history_actions"],
            valid=batch["history_mask"],
            instruction=InstructionFeatures(batch["instruction_tokens"], batch["instruction_mask"]),
            validate_values=validate_values,
        )

    def forward(
        self, batch: dict[str, Tensor], *, future_visual_noisy: Tensor,
        future_actions_noisy: Tensor, flow_time: Tensor,
    ) -> SubgoalJointPrediction:
        """组织监督训练前向传播；步数和联合流使用示教目标，部署时由调用方传入模型自产目标。"""
        history = self.encode_observation_batch(batch)
        target_goal = batch["goal_features"]
        return SubgoalJointPrediction(
            goal_features=self.predict_goal(history),
            step_logits=self.predict_steps(history, goal_features=target_goal),
            velocity=self.predict_joint_velocity(
                history,
                goal_features=target_goal,
                chunk_steps=batch["chunk_steps"],
                future_visual_noisy=future_visual_noisy,
                future_actions_noisy=future_actions_noisy,
                flow_time=flow_time,
            ),
        )
