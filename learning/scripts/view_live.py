"""实时窗口：在 WSLg 里弹出 MuJoCo 查看器，让机械臂把示教 episode 的动作逐步"演"一遍。

    .\\start-wm-lab.ps1 python /mnt/e/Research/Job/learning/scripts/view_live.py [episode_index] [速度倍率]
窗口里可以：鼠标左键拖动旋转、右键拖动平移、滚轮缩放、空格暂停（查看器自带）。
说明：这是回放示教动作的探索性演示。示教帧率（10 fps）与仿真控制频率（20Hz）、示教是否从这个初始状态出发都没有核对过，
所以机械臂不一定能完成任务；终点是否成功会如实打印，不代表任何评测结果。
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import pandas as pd
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv

ROOT = Path("/mnt/e/Research/Job")
D = ROOT / "wm-robot-lab/data/libero_demonstrations/lerobot_libero"
EPISODE = int(sys.argv[1]) if len(sys.argv) > 1 else 1272
SPEED = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
STEP_SECONDS = 0.1 / SPEED          # 每步在屏幕上停留的时间；示教是 10 fps

frames = pd.concat([pd.read_parquet(p) for p in sorted((D / "data").rglob("*.parquet"))])
ep = frames[frames.episode_index == EPISODE].sort_values("frame_index")
actions = np.stack(ep["action"].to_numpy()).astype(np.float64)
print(f"episode {EPISODE}：{len(actions)} 步动作")

suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(0), camera_heights=128, camera_widths=128,
                         camera_names=["agentview", "robot0_eye_in_hand"])
try:
    env.seed(7)
    env.reset()
    env.set_init_state(suite.get_task_init_states(0)[0])
    for _ in range(10):
        env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
    model, data = env.sim.model._model, env.sim.data._data
    with mujoco.viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as v:
        with v.lock():
            v.cam.lookat[:] = [0.0, 0.0, 0.9]
            v.cam.distance, v.cam.azimuth, v.cam.elevation = 1.6, 180, -30
            # 模型里 group 0 是"碰撞几何"（机械臂绿色、夹爪蓝色、物体半透明灰），group 1 是真正的外观；
            # 查看器默认两组一起画，重叠处会闪成斑块。仿真相机只渲染 group 1，所以这里默认只画 group 1，
            # 命令行第 3 个参数写 collision 则同时显示碰撞几何（用来检查碰撞形状）。
            v.opt.geomgroup[0] = 1 if (len(sys.argv) > 3 and sys.argv[3] == "collision") else 0
        print("窗口已弹出（如果看不到，检查任务栏里有没有新窗口）。3 秒后开始回放…")
        for _ in range(30):
            v.sync()
            time.sleep(0.1)
        success = False
        for i, a in enumerate(actions):
            if not v.is_running():
                print("窗口被关闭，提前结束")
                break
            t = time.perf_counter()
            _, _, done, _ = env.step(a)
            v.sync()
            success = success or bool(env.check_success())
            time.sleep(max(0.0, STEP_SECONDS - (time.perf_counter() - t)))
        print(f"回放结束：环境判定成功 = {success}（探索性结果，见脚本说明）")
        for _ in range(30):
            if not v.is_running():
                break
            v.sync()
            time.sleep(0.1)
finally:
    env.close()
# 同一进程里同时有离屏 EGL 上下文和 GLFW 窗口，正常退出时会在清理阶段崩溃（退出码 139）。
# 结果已经打印，直接结束进程以跳过这段清理。
import os

sys.stdout.flush()
os._exit(0)
