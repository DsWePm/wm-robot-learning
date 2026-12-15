"""计算路线一目标、步数和联合流匹配损失，并从噪声联合采样未来视觉特征与动作。"""

import torch
from torch.nn import functional as F

from joint_transformer import JointVelocity
from route_one_subgoals import MAX_CHUNK_STEPS
from world_model import A_DIM, F_DIM, N_CELLS


def masked_step_mse(prediction, target, valid):
    """先对每个有效控制步的特征维求均方误差，再按有效步数平均，排除补齐位置。"""
    error = (prediction.float() - target.float()).square().flatten(2).mean(dim=-1)
    return error.masked_fill(~valid, 0).sum() / valid.sum()


def visual_losses(estimate, target, valid=None):
    """计算固定和腕部的等权均值，单视角沿用原公式。分项只供日志使用。"""
    def score(x, y):
        """目标按样本平均，未来流速度仅按有效控制步平均。"""
        return F.mse_loss(x.float(), y.float()) if valid is None else masked_step_mse(x, y, valid)

    if estimate.shape != target.shape:
        raise ValueError("相机预测与监督的形状不一致。")
    if estimate.size(-2) == N_CELLS:
        return score(estimate, target), {}
    if estimate.size(-2) != 2 * N_CELLS:
        raise ValueError("视觉标签须为单视角或固定、腕部两个完整视角。")
    fixed = score(estimate[..., :N_CELLS, :], target[..., :N_CELLS, :])
    wrist = score(estimate[..., N_CELLS:, :], target[..., N_CELLS:, :])
    return (fixed + wrist) / 2, {"fixed": fixed.detach(), "wrist": wrist.detach()}


def supervised_losses(model, batch, *, joint: bool, generator=None, measure_steps=False, packed=False, view_metrics=None):
    # 按长度裁剪的训练采样器已在 CPU 端检查动作、历史与长度是否合法。
    """计算目标特征 MSE 和步数交叉熵；联合阶段增加视觉与动作流速度的掩码 MSE。
    
    输入批次提供示教目标、未来动作及对应执行后视觉；噪声和流时间由给定随机流生成。
    返回各项损失及可选的步数命中计数，不在此处决定各损失权重。"""
    history = model.encode_observation_batch(batch, validate_values=not packed)
    goal = batch["goal_features"]
    logits = model.predict_steps(history, goal, validate_values=not packed)
    goal_loss, parts = visual_losses(model.predict_goal(history), goal)
    if view_metrics is not None:
        view_metrics.update({"goal_" + name: value for name, value in parts.items()})
    losses = {
        "goal": goal_loss,
        "steps": F.cross_entropy(logits.float(), batch["step_targets"]),
    }
    step_counts = None
    if measure_steps:
        with torch.no_grad():
            prediction = logits.argmax(dim=1)
            within_two = (prediction < MAX_CHUNK_STEPS) & ((prediction + 1 - batch["remaining_steps"]).abs() <= 2)
            finite = batch["remaining_steps"] <= MAX_CHUNK_STEPS
            step_counts = torch.stack(((within_two & finite).sum(), finite.sum(),
                                      ((prediction == MAX_CHUNK_STEPS) & ~finite).sum(), (~finite).sum()))
    if not joint:
        return losses, step_counts

    # 去掉尾部补齐位置，让注意力只处理本批需要的未来步。
    slots = batch["future_features"].size(1) if packed else int(batch["chunk_steps"].max().item())
    visual = batch["future_features"][:, :slots]
    actions = batch["future_actions"][:, :slots]
    time = torch.rand(visual.size(0), device=visual.device, generator=generator)
    visual_noise = torch.randn(visual.shape, device=visual.device, generator=generator)
    action_noise = torch.randn(actions.shape, device=actions.device, generator=generator)
    velocity = model.predict_joint_velocity(
        history,
        goal_features=goal,
        chunk_steps=batch["chunk_steps"],
        future_visual_noisy=torch.lerp(visual_noise, visual, time[:, None, None, None]),
        future_actions_noisy=torch.lerp(action_noise, actions, time[:, None, None]),
        flow_time=time,
        validate_values=not packed,
    )
    losses["visual"], parts = visual_losses(velocity.visual, visual - visual_noise, velocity.valid_steps)
    if view_metrics is not None:
        view_metrics.update({"visual_" + name: value for name, value in parts.items()})
    losses["actions"] = masked_step_mse(velocity.actions, actions - action_noise, velocity.valid_steps)
    return losses, step_counts


@torch.inference_mode()
def sample_joint_flow(model, history, *, goal_features, chunk_steps, iterations, generator=None, noise=None):
    """从高斯噪声用 Euler 积分联合生成未来视觉和标准化动作，输出有效步掩码。
    
    目标、动作块长度和积分次数由调用方提供；可传入固定噪声复现配对对照。
    积分次数属于去噪计算次数，与机器人实际执行步数不同。"""
    if iterations < 1:
        raise ValueError("Flow sampling needs at least one integration step.")
    batch_size = chunk_steps.size(0)
    slots = int(chunk_steps.max().item())
    device = goal_features.device
    # 视觉有两路时每步生成两组格子，动作始终只有一组七维控制量。
    visual_shape = (batch_size, slots, goal_features.size(-2), F_DIM)
    action_shape = (batch_size, slots, A_DIM)
    if noise is None:
        visual = torch.randn(visual_shape, device=device, generator=generator)
        actions = torch.randn(action_shape, device=device, generator=generator)
    else:
        visual, actions = noise
        if (visual.shape != visual_shape or actions.shape != action_shape
                or visual.device != device or actions.device != device):
            raise ValueError("Initial noise must match the visual and action shapes and device.")
    for index in range(iterations):
        time = torch.full((batch_size,), index / iterations, device=device)
        velocity = model.predict_joint_velocity(
            history, goal_features=goal_features, chunk_steps=chunk_steps,
            future_visual_noisy=visual, future_actions_noisy=actions, flow_time=time,
        )
        visual = visual + velocity.visual.float() / iterations
        actions = actions + velocity.actions.float() / iterations
    valid = velocity.valid_steps
    return JointVelocity(visual.masked_fill(~valid[..., None, None], 0),
                         actions.masked_fill(~valid[..., None], 0), valid)
