"""从相同仿真状态比较 CPU、GPU 和示教图像，输出画面差异与拼图，辅助检查视觉输入。

分三步（每步一条命令，见 logbook 或对话中的教学）：
    GALLIUM_DRIVER=llvmpipe：python compare_render.py render cpu
    默认（GPU）            ：python compare_render.py render gpu
    python compare_render.py compare
只读示教数据与写 outputs；对比图保存在 learning/reports/task-views/render_compare.png。"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/denni/Job")
D = ROOT / "wm-robot-lab/data/libero_demonstrations/lerobot_libero"
TMP = ROOT / "wm-robot-lab/outputs/d1h6"
TMP.mkdir(parents=True, exist_ok=True)
EPISODE, SIZE = 1272, 256
mode = sys.argv[1]

if mode == "render":
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    from OpenGL import GL

    tag = sys.argv[2]
    suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(0), camera_heights=SIZE, camera_widths=SIZE,
                             camera_names=["agentview", "robot0_eye_in_hand"])
    try:
        env.seed(7)
        env.reset()
        env.set_init_state(suite.get_task_init_states(0)[0])
        for _ in range(10):
            obs, *_ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        np.savez(TMP / f"render_{tag}.npz", agent=obs["agentview_image"][::-1, ::-1], wrist=obs["robot0_eye_in_hand_image"][::-1, ::-1])
        print(f"[{tag}] 渲染器 {renderer}，已保存 render_{tag}.npz")
    finally:
        env.close()
    sys.stdout.flush()

else:
    import pandas as pd
    from PIL import Image
    from torchcodec.decoders import VideoDecoder

    cpu, gpu = np.load(TMP / "render_cpu.npz"), np.load(TMP / "render_gpu.npz")
    meta = pd.read_parquet(D / "meta/episodes/chunk-000/file-000.parquet")
    row = meta[meta.episode_index == EPISODE].iloc[0]
    ds = {}
    for key, name in (("image", "agent"), ("image2", "wrist")):
        p = D / f"videos/observation.images.{key}/chunk-000/file-{int(row[f'videos/observation.images.{key}/file_index']):03d}.mp4"
        t0 = float(row[f"videos/observation.images.{key}/from_timestamp"])
        ds[name] = VideoDecoder(str(p)).get_frame_played_at(t0).data.permute(1, 2, 0).numpy()   # 示教第 0 帧

    def stats(a, b):
        """计算两张图的平均像素差和超过既有阈值的像素比例。"""
        d = np.abs(a.astype(float) - b.astype(float))
        return f"平均绝对差 {d.mean():5.2f}/255  差>10 的像素占 {(d.max(-1) > 10).mean() * 100:5.1f}%"

    for name in ("agent", "wrist"):
        print(f"== {name}")
        print("  CPU 渲染 vs GPU 渲染 :", stats(cpu[name], gpu[name]))
        print("  GPU 渲染 vs 示教第0帧:", stats(gpu[name], ds[name]))
        print("  CPU 渲染 vs 示教第0帧:", stats(cpu[name], ds[name]))
        print("  各通道均值 CPU/GPU/示教:", cpu[name].mean((0, 1)).round(1), gpu[name].mean((0, 1)).round(1), ds[name].mean((0, 1)).round(1))
    amp = lambda a, b: np.clip(np.abs(a.astype(float) - b.astype(float)) * 5, 0, 255).astype(np.uint8)   # 差异放大 5 倍便于肉眼看
    rows = [np.concatenate([cpu[n], gpu[n], ds[n], amp(cpu[n], gpu[n])], axis=1) for n in ("agent", "wrist")]
    out = ROOT / "learning/reports/task-views/render_compare.png"
    Image.fromarray(np.concatenate(rows, axis=0)).save(out)
    print("对比图（每行：CPU、GPU、示教第0帧、CPU-GPU 差异×5）：", out)
