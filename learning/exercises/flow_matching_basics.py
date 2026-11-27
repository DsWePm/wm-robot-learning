"""Flow Matching 与 DreamZero 练习。从线性路径到机器人动作块。"""


def f01_interpolate(noise, clean, time):
    """F01 每条样本从 noise（t=0）走向 clean（t=1）。

    noise 和 clean 的形状为 (B, ...)，time 是每条样本的进度，形状为 (B,)。
    例子：noise=0，clean=4，time=0.25，结果为 1。
    提示：给 time 增加长度为 1 的轴，以便广播到每条样本的特征。
    """
    raise NotImplementedError


def f02_target_velocity(noise, clean):
    """F02 给出 F01 的直线路径在任意时刻的速度，返回形状与 clean 一致。

    提示：速度是位置对进度 time 的导数。思考从 -2 走到 4 时，方向和值分别是什么。
    """
    raise NotImplementedError


def f03_euler_sample(noise, steps, velocity):
    """F03 从 t=0 走到 t=1，做 steps 次 Euler 更新，返回最后的状态。

    velocity(x, t) 用当前位置和当前时刻算这一步的速度。
    给定 noise 后，按函数返回值更新。steps 小于 1 时抛出 ValueError。
    提示：每次先读速度，再把速度乘以一个时间小步。保留原 noise 数组。
    """
    raise NotImplementedError


def d01_future_pairs(frames, actions, history, horizon):
    """D01 返回从当前时刻开始的两项监督目标（未来帧，实际动作）。

    输入的第 0 轴是时间。action[t] 从 frame[t] 出发，执行后看到 frame[t+1]。
    history 包括最后一张真实帧。history=2、horizon=3 时，用 frame[2:5] 和 action[1:4]。
    输入长度不够，或者 history、horizon 小于 1 时抛出 ValueError。
    """
    raise NotImplementedError


def d02_action_prefix(planned_actions, execute_steps):
    """D02 从一个动作计划拿实际先执行的前缀。

    沿第 0 轴取 execute_steps 个动作，保留其他维度。先执行这段，再看新观测。
    execute_steps 必须在 1 到计划总长度之间，否则抛出 ValueError。
    """
    raise NotImplementedError


def d03_confirm_lift(bowl, wrist, rest_z, follow_tolerance):
    """D03 返回试抬第一次得到确认的观测下标。若未确认，返回 None。

    bowl、wrist 各为 (帧数, 3)，使用米。只输入已经进入试抬阶段的真实观测。
    每次检查最近连续 3 帧。每帧碗离落稳高度至少 0.03 米，手高于试抬开始时。
    三帧里的“碗位置减去手位置”相对于第一帧的最大欧氏位移须在 follow_tolerance 内。
    follow_tolerance 是练习传入的量，流程里实际怎么取仍待确认。
    """
    raise NotImplementedError
