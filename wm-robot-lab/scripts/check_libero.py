"""检查 LIBERO 重置、动作控制、双相机渲染和视频解码，确认仿真工具链可用。"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import av
import numpy as np
import torch
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
from lerobot.envs.libero import LiberoEnv
from OpenGL import GL
from PIL import Image
from torchcodec.decoders import VideoDecoder


def main() -> None:
    """组织本文件执行流程：检查 LIBERO 重置、动作控制、双相机渲染和视频解码，确认仿真工具链可用。"""
    output = Path(__file__).resolve().parents[1] / "outputs" / "smoke"
    output.mkdir(parents=True, exist_ok=True)
    suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    task = suite.get_task(0)
    started = time.perf_counter()
    env = OffScreenRenderEnv(
        bddl_file_name=suite.get_task_bddl_file_path(0),
        camera_heights=128,
        camera_widths=128,
        camera_names=["agentview", "robot0_eye_in_hand"],
    )
    frames = []
    try:
        env.seed(7)
        obs = env.reset()
        renderer = GL.glGetString(GL.GL_RENDERER).decode()
        action_low, action_high = env.env.action_spec
        assert action_low.shape == (7,)
        assert np.isfinite(env.get_sim_state()).all()
        initial_position = obs["robot0_eef_pos"].copy()
        max_displacement = 0.0
        for step in range(30):
            action = np.zeros(7)
            action[0] = 0.05 if step < 15 else -0.05
            action[-1] = -1
            assert np.all(action >= action_low) and np.all(action <= action_high)
            obs, reward, done, _ = env.step(action)
            assert np.isfinite(env.get_sim_state()).all()
            max_displacement = max(
                max_displacement, float(np.linalg.norm(obs["robot0_eef_pos"] - initial_position))
            )
            frame = np.ascontiguousarray(obs["agentview_image"][::-1])
            assert frame.shape == (128, 128, 3) and frame.std() > 1
            wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1])
            assert wrist.shape == (128, 128, 3) and wrist.std() > 1
            frames.append(frame)
            if done:
                break
        final_position = obs["robot0_eef_pos"].copy()
        assert max_displacement > 1e-5
        Image.fromarray(frames[-1]).save(output / "libero_agentview.png")
        Image.fromarray(wrist).save(output / "libero_wrist.png")
    finally:
        env.close()

    video_path = output / "libero_preview.mp4"
    with av.open(str(video_path), mode="w") as container:
        stream = container.add_stream("libx264", rate=20)
        stream.width, stream.height = 128, 128
        stream.pix_fmt = "yuv420p"
        for frame in frames:
            for packet in stream.encode(av.VideoFrame.from_ndarray(frame, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    decoder = VideoDecoder(str(video_path), device="cpu")
    decoded = decoder[0]
    assert decoded.shape == (3, 128, 128) and torch.isfinite(decoded.float()).all()
    assert len(decoder) == len(frames)

    wrapped = LiberoEnv(
        task_suite=suite,
        task_id=0,
        task_suite_name="libero_spatial",
        obs_type="pixels_agent_pos",
        observation_width=128,
        observation_height=128,
        init_states=True,
    )
    try:
        wrapped_obs, _ = wrapped.reset(seed=7)
        assert wrapped.observation_space.contains(wrapped_obs)
        wrapped_obs, _, terminated, truncated, info = wrapped.step(
            np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        )
        assert wrapped.observation_space.contains(wrapped_obs)
        assert isinstance(terminated, (bool, np.bool_)) and isinstance(truncated, (bool, np.bool_))
        assert "is_success" in info
    finally:
        wrapped.close()

    report = {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark": "libero_spatial",
        "task": task.name,
        "language_instruction": task.language,
        "backend": os.environ.get("MUJOCO_GL"),
        "opengl_renderer": renderer,
        "steps": len(frames),
        "action_dim": 7,
        "camera_shape": [128, 128, 3],
        "camera_count": 2,
        "end_effector_displacement_m": float(np.linalg.norm(final_position - initial_position)),
        "max_end_effector_displacement_m": max_displacement,
        "torchcodec_decoded_frames": len(decoder),
        "lerobot_gymnasium_wrapper_with_init_states": True,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "scope": "Simulation installation smoke test; scripted motion is not a trained policy.",
    }
    (output / "libero_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
