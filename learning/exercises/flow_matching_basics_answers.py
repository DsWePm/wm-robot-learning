"""Flow Matching 与 DreamZero 练习的参考答案。"""

import numpy as np


def f01_interpolate(noise, clean, time):
    """参考实现：F01 每条样本从 noise（t=0）走向 clean（t=1）。"""
    t = np.asarray(time).reshape((-1,) + (1,) * (noise.ndim - 1))
    return (1 - t) * noise + t * clean


def f02_target_velocity(noise, clean):
    """参考实现：F02 给出 F01 的直线路径在任意时刻的速度，返回形状与 clean 一致。"""
    return clean - noise


def f03_euler_sample(noise, steps, velocity):
    """参考实现：F03 从 t=0 走到 t=1，做 steps 次 Euler 更新，返回最后的状态。"""
    if steps < 1:
        raise ValueError("At least one integration step is needed.")
    current = noise.copy()
    dt = 1 / steps
    for index in range(steps):
        current = current + dt * velocity(current, index * dt)
    return current


def d01_future_pairs(frames, actions, history, horizon):
    """参考实现：D01 返回从当前时刻开始的两项监督目标（未来帧，实际动作）。"""
    if history < 1 or horizon < 1:
        raise ValueError("History and horizon must be positive.")
    stop = history + horizon
    if stop > len(frames) or stop - 1 > len(actions):
        raise ValueError("The trajectory is shorter than the requested window.")
    return frames[history:stop], actions[history - 1:stop - 1]


def d02_action_prefix(planned_actions, execute_steps):
    """参考实现：D02 从一个动作计划拿实际先执行的前缀。"""
    if not 1 <= execute_steps <= len(planned_actions):
        raise ValueError("Execution steps must fit inside the plan.")
    return planned_actions[:execute_steps]


def d03_confirm_lift(bowl, wrist, rest_z, follow_tolerance):
    """参考实现：D03 返回试抬第一次得到确认的观测下标。若未确认，返回 None。"""
    relative = bowl - wrist
    for end in range(2, len(bowl)):
        window = slice(end - 2, end + 1)
        high_enough = np.all(bowl[window, 2] - rest_z >= 0.03)
        hand_up = np.all(wrist[window, 2] > wrist[0, 2])
        moves_with_hand = np.all(
            np.linalg.norm(relative[window] - relative[end - 2], axis=1) <= follow_tolerance
        )
        if high_enough and hand_up and moves_with_hand:
            return end
    return None
