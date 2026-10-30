"""在 LIBERO 真实场景里测一步的耗时（含物理、控制器、渲染两路相机），看 CPU / GPU 渲染的差别。

    .\\start-wm-lab.ps1 python /mnt/e/Research/Job/learning/scripts/bench_render.py
    .\\start-wm-lab.ps1 env GALLIUM_DRIVER=d3d12 python /mnt/e/Research/Job/learning/scripts/bench_render.py
只测速度，不保存任何文件。每个分辨率：先空跑 20 步预热，再计时 100 步。
"""
import os
import time

import numpy as np
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from OpenGL import GL

suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
inits = suite.get_task_init_states(0)
print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"), "| GALLIUM_DRIVER =", os.environ.get("GALLIUM_DRIVER"))
action = np.array([0.05, 0, 0, 0, 0, 0, -1.0])
for size in (128, 256):
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(0), camera_heights=size, camera_widths=size,
                             camera_names=["agentview", "robot0_eye_in_hand"])
    try:
        env.seed(7)
        t0 = time.perf_counter()
        env.reset()
        env.set_init_state(inits[0])
        t_reset = time.perf_counter() - t0
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        for _ in range(20):
            env.step(action)
        t = time.perf_counter()
        for _ in range(100):
            env.step(action)
        per_step = (time.perf_counter() - t) / 100 * 1000
        print(f"{size}x{size} 两路相机 | 渲染器 {renderer} | 重置 {t_reset:.1f} 秒 | 每步 {per_step:.1f} 毫秒（约 {1000 / per_step:.0f} 步/秒）")
    finally:
        env.close()
