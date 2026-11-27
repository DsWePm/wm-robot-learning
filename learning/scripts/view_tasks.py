"""生成目标任务的官方初始状态图和双视角示教视频，方便人工查看任务。

A. 仿真里每个任务的几个官方初始状态（测试池 / 验证池 / 备用池各取样）→ reports/task-views/<任务>_inits.png
  B. 示教数据里每个任务的一条真人演示 → reports/task-views/demo_<task_index>_ep<episode>.mp4（左 agentview，右 wrist；10 fps）

在 wm-robot-lab 环境里运行（CPU 渲染，约 1 分钟）：
    bash scripts/run.sh python /home/denni/Job/learning/scripts/view_tasks.py
示教视频只处理已经下载的 mp4；缺失的会提示，不会自动下载。"""
from pathlib import Path

import av
import numpy as np
import pandas as pd
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from PIL import Image, ImageDraw
from torchcodec.decoders import VideoDecoder

ROOT = Path("/home/denni/Job")
D = ROOT / "wm-robot-lab/data/libero_demonstrations/lerobot_libero"
OUT = ROOT / "learning/reports/task-views"
OUT.mkdir(parents=True, exist_ok=True)
TASKS = {  # task_index(数据集) : (LIBERO 任务名, 简称)
    34: ("pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate", "task34_between_plate_and_ramekin"),
    38: ("pick_up_the_black_bowl_from_table_center_and_place_it_on_the_plate", "task38_table_center"),
}
INITS = [(0, "test pool"), (4, "test pool"), (10, "validation pool"), (30, "reserve")]
SIZE = 256
# 注意：LIBERO 原始图像要旋转 180°（上下、左右都翻）才与数据集一致；只上下翻会得到左右镜像。


def label(img, text):
    """在任务图像顶部绘制可读标签，返回带标注的图像。"""
    im = Image.fromarray(img)
    ImageDraw.Draw(im).rectangle([0, 0, SIZE, 14], fill=(0, 0, 0))
    ImageDraw.Draw(im).text((3, 1), text, fill=(255, 255, 255))
    return np.asarray(im)


# ------------------------------------------------------------------ A. 仿真初始状态
suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
names = [suite.get_task(i).name for i in range(suite.n_tasks)]
for tk, (name, short) in TASKS.items():
    tid = names.index(name)
    task = suite.get_task(tid)
    print(f"[{short}] 套件内任务序号 {tid}；指令：{task.language}")
    init_states = suite.get_task_init_states(tid)
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(tid), camera_heights=SIZE, camera_widths=SIZE,
                             camera_names=["agentview", "robot0_eye_in_hand"])
    tiles = []
    try:
        env.seed(7)
        env.reset()
        for i, pool in INITS:
            env.set_init_state(init_states[i])
            for _ in range(10):  # 与 LeRobot 一致：先发若干空动作让物体稳定
                obs, *_ = env.step(np.array([0, 0, 0, 0, 0, 0, -1.0]))
            main = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            tiles.append(np.concatenate([label(main, f"init {i} ({pool}) agentview"), label(wrist, "wrist")], axis=0))
    finally:
        env.close()
    Image.fromarray(np.concatenate(tiles, axis=1)).save(OUT / f"{short}_inits.png")
    print("   保存", OUT / f"{short}_inits.png")

# ------------------------------------------------------------------ B. 示教演示视频
meta = pd.read_parquet(D / "meta/episodes/chunk-000/file-000.parquet")
frames = pd.concat([pd.read_parquet(p, columns=["episode_index", "task_index", "frame_index"]) for p in sorted((D / "data").rglob("*.parquet"))])
ep_task = frames.groupby("episode_index")["task_index"].first()
for tk, (name, short) in TASKS.items():
    e = int(ep_task[ep_task == tk].index[0])
    row = meta[meta.episode_index == e].iloc[0]
    paths, ok = [], True
    for key in ("image", "image2"):
        p = D / f"videos/observation.images.{key}/chunk-000/file-{int(row[f'videos/observation.images.{key}/file_index']):03d}.mp4"
        ok &= p.exists()
        paths.append(p)
    if not ok:
        print(f"[{short}] episode {e} 的视频未下载（需要 {[p.name for p in paths]}，约 50MB），跳过")
        continue
    t0, n = float(row["videos/observation.images.image/from_timestamp"]), int(row["length"])

    def decode(p):   # 按帧号取：元数据起点有浮点误差（如 49.99999999999999），按时间区间取会多拿到上一个 episode 的最后一帧
        """按元数据换算出的起始帧和长度解码示教视频，返回按时间排列的彩色像素。"""
        dec = VideoDecoder(str(p))
        first = round(t0 * dec.metadata.average_fps)
        return dec.get_frames_in_range(first, first + n).data.permute(0, 2, 3, 1).numpy()
    main, wrist = (decode(p) for p in paths)
    out = OUT / f"demo_{short}_ep{e}.mp4"
    with av.open(str(out), mode="w") as c:
        s = c.add_stream("libx264", rate=10)
        s.width, s.height, s.pix_fmt = 2 * SIZE, SIZE, "yuv420p"
        for a, b in zip(main, wrist):
            for pk in s.encode(av.VideoFrame.from_ndarray(np.concatenate([a, b], axis=1), format="rgb24")):
                c.mux(pk)
        for pk in s.encode():
            c.mux(pk)
    print(f"[{short}] 示教 episode {e}：{len(main)} 帧 -> {out}")
