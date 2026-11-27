"""封装 LIBERO 环境创建、初始状态恢复、相机与机械臂观测转换和公共闭环执行。

约定（来自 D1 实测，见 learning/reports/replay-alignment.md）：
- 数据集的一帧 = 仿真的一个控制步：策略每一步输出一个动作，执行一次；
- 每个回合先 env.reset() 再 set_init_state——这样仿真是逐位确定的（只设初始状态时不完全确定）；
- 画面旋转 180°（[::-1, ::-1]）才和示教一致；
- 状态 8 维 = 末端位置 3 + 末端姿态的轴角 3 + 夹爪两指位置 2（与数据集 observation.state 的约定一致，评估脚本的 --check-state 会核对）。
策略的接口：一个对象，有 reset() 和 act(obs) -> 7 维动作（取值 [-1, 1]）。"""
import time

import numpy as np

SUITE_ID = {34: 0, 38: 2}                         # 数据集任务号 → LIBERO-Spatial 里的任务号（configs/tasks.yaml）
TASK_NAME = {34: "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate",
             38: "pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate"}
NOOP = np.array([0, 0, 0, 0, 0, 0, -1.0])         # 不动、夹爪张开


def make_env(task, size=256):
    """按任务创建离屏 LIBERO 环境和官方初始状态；使用末端位姿增量控制。"""
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    sid = SUITE_ID[task]
    assert suite.get_task(sid).name == TASK_NAME[task], f"任务对不上：{suite.get_task(sid).name}"
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(sid), camera_heights=size, camera_widths=size,
                             camera_names=["agentview"])
    env.seed(0)
    env.reset()
    if hasattr(env.env, "horizon"):
        env.env.horizon = 100000                  # 回合长度由我们自己的 max_steps 控制
    return env, suite.get_task_init_states(sid)


def layout_seed(task, init, base=0):
    """固定物体（柜子、炉子）摆放用的随机种子，只由 (任务, 初始状态) 决定。
    为什么需要：LIBERO 的固定物体不在初始状态向量里，每次 env.reset() 都用全局 np.random 重新摆放（位置抖动约 1–2 cm）；
    set_init_state 只恢复机械臂和可动物体。不固定这个种子，同一个初始状态在不同回合里的画面就不同。"""
    return base * 100000 + task * 1000 + init


def reset_to(env, init, layout_seed=None):
    """先 reset 再设初始状态，并清零回合计数。返回观测。
    物理部分（机械臂、可动物体）逐位确定；固定物体的摆放取决于 np.random，传 layout_seed 才能复现画面。"""
    if layout_seed is not None:
        np.random.seed(layout_seed)
    env.reset()
    obs = env.set_init_state(init)
    env.env.timestep, env.env.done = 0, False
    if obs is None:
        obs = env.env._get_observations(force_update=True)
    return obs


def success(env):
    """读取环境自身的任务成功判定，返回布尔值。"""
    return bool(env.env._check_success())


def obs_image(obs):
    """取出固定相机图像并翻转为与示教一致的方向，返回连续内存的像素数组。"""
    return np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])


def state_from_obs(obs):
    """拼接末端位置三维、轴角姿态三维和两指位置，返回八维机械臂状态。"""
    from robosuite.utils.transform_utils import quat2axisangle
    return np.concatenate([obs["robot0_eef_pos"], quat2axisangle(obs["robot0_eef_quat"]), obs["robot0_gripper_qpos"]]).astype(np.float64)


def run_episode(env, init, policy, max_steps=220, settle=10, record=False, layout_seed=None, on_step=None):
    """跑一个回合。settle：开始前先执行几步“不动”让物体落稳（初始状态里物体可能略微悬空）。
    layout_seed：固定物体摆放的种子（见 layout_seed()）；None 表示沿用全局随机数（与 LIBERO 官方评估相同，不可复现）。
    on_step：可选回调 on_step(t, obs, action)，落稳后先以 t=-1、action=None 调一次，之后每步调用（用于记录物体位置等诊断信息）。
    返回 dict：success、steps（策略执行的步数）、seconds，以及 record=True 时的画面列表 frames。"""
    obs = reset_to(env, init, layout_seed)
    for _ in range(settle):
        obs, _, _, _ = env.step(NOOP)
    policy.reset()
    if on_step:
        on_step(-1, obs, None)
    frames = [obs_image(obs)] if record else None
    t0 = time.perf_counter()
    for t in range(max_steps):
        a = np.clip(np.asarray(policy.act(obs), dtype=np.float64), -1.0, 1.0)
        obs, _, _, _ = env.step(a)
        if on_step:
            on_step(t, obs, a)
        if record:
            frames.append(obs_image(obs))
        if success(env):
            return {"success": True, "steps": t + 1, "seconds": time.perf_counter() - t0, "frames": frames}
    return {"success": False, "steps": max_steps, "seconds": time.perf_counter() - t0, "frames": frames}
