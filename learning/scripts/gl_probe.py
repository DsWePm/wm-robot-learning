"""查看当前用的是 CPU 还是 GPU 渲染，并粗测渲染速度（一个只有球和地面的小场景，不是 LIBERO）。

    .\\start-wm-lab.ps1 python /mnt/e/Research/Job/learning/scripts/gl_probe.py
    .\\start-wm-lab.ps1 env GALLIUM_DRIVER=d3d12 python /mnt/e/Research/Job/learning/scripts/gl_probe.py
"""
import os
import time

import mujoco
from OpenGL import GL

XML = "<mujoco><worldbody><light pos='0 0 3'/><geom type='sphere' size='.3' rgba='1 0 0 1'/><geom type='plane' size='2 2 .1'/></worldbody></mujoco>"
model = mujoco.MjModel.from_xml_string(XML)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
renderer = mujoco.Renderer(model, 256, 256)
renderer.update_scene(data)
renderer.render()  # 第一次渲染会创建 OpenGL 上下文
print("MUJOCO_GL =", os.environ.get("MUJOCO_GL"), "| GALLIUM_DRIVER =", os.environ.get("GALLIUM_DRIVER"))
print("实际渲染器:", GL.glGetString(GL.GL_RENDERER).decode())
t = time.perf_counter()
for _ in range(100):
    renderer.update_scene(data)
    renderer.render()
print(f"100 帧 256x256 渲染耗时 {time.perf_counter() - t:.2f} 秒")
renderer.close()
