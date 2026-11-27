"""把逐帧对齐的原示教与新接触证据绘成时间图和Windows录像；不执行仿真或训练。"""

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import ListedColormap
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/mnt/c/Windows/Fonts/msyh.ttc"
VIDEO_FPS = 10  # 沿用项目已有半速录像显示；不改变原始每步观测的采样频率。


def video_frame(images, evidence, frame, task, episode, fonts):
    """展示原观测和同帧左右接触，只写原始证据，不生成持物类别结论。"""
    canvas = Image.new("RGB", (1152, 864), "#f2f1ed")
    draw = ImageDraw.Draw(canvas)
    title, text, small = fonts
    draw.text((28, 16), f"已有示教接触取证  任务{task}／示教{episode}", font=title, fill="#20221f")
    draw.text((28, 60), "原动作重放；图像取自原录制；不是9,000次模型新执行的结果", font=small, fill="#454b43")
    draw.text((28, 104), f"观测帧 {frame}/{len(images)-1}", font=text, fill="#20221f")
    canvas.paste(Image.fromarray(images[frame]).resize((512, 512), Image.Resampling.LANCZOS), (28, 154))
    cards = [
        ("左指垫接触目标碗", bool(evidence["left_pad_contact"][frame])),
        ("右指垫接触目标碗", bool(evidence["right_pad_contact"][frame])),
        ("两侧指垫同时接触", bool(evidence["both_pads_contact"][frame])),
        ("两侧整个手指接触", bool(evidence["left_finger_contact"][frame]
                                  and evidence["right_finger_contact"][frame])),
    ]
    for i, (label, present) in enumerate(cards):
        y = 160 + i * 75
        draw.rectangle((576, y, 1116, y+58), fill="#e2eadf" if present else "#e6e5df")
        draw.text((590, y+13), label + ("：有" if present else "：无"),
                  font=text, fill="#1d6a42" if present else "#54584f")
    width = float(evidence["actual_gripper_width_m"][frame] * 100)
    bowl = evidence["objects"][:, 0, 2]
    rise = float((bowl[frame] - bowl[0]) * 100)
    draw.text((580, 491), f"实际指间距：{width:.2f} cm", font=text, fill="#20221f")
    draw.text((580, 536), f"碗相对初始高度：{rise:.2f} cm", font=text, fill="#20221f")
    if frame < len(evidence["actions"]):
        command = "合爪" if evidence["actions"][frame, 6] > 0 else "开爪"
        draw.text((580, 581), f"下一步原示教命令：{command}", font=text, fill="#20221f")
    else:
        draw.text((580, 581), "原录制末帧，无下一动作", font=text, fill="#20221f")
    draw.text((28, 712), "接触与稳定持物需要区分：这里未贴“拿着／没拿着”的训练标签。", font=text, fill="#454b43")
    draw.text((28, 758), "全部机械臂、物体位置和环境标记已与原记录逐帧精确核对。", font=small, fill="#454b43")
    draw.text((28, 804), "半速显示；首尾定格只用于看录像，不额外推进仿真或添加动作。", font=small, fill="#454b43")
    return np.asarray(canvas)


def render_timeline(images, evidence, output):
    """绘制实际开度、碗高度和四类原始接触时间线，不选择标签阈值。"""
    font_manager.fontManager.addfont(FONT)
    name = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams.update({"font.family": name, "axes.unicode_minus": False})
    frames = np.arange(len(images))
    bowl_rise = (evidence["objects"][:, 0, 2] - evidence["objects"][0, 0, 2]) * 100
    width = evidence["actual_gripper_width_m"] * 100
    flags = np.stack([evidence[key] for key in
                      ("left_pad_contact", "right_pad_contact", "left_finger_contact", "right_finger_contact")])
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.3), gridspec_kw={"height_ratios": [2, 1.3]}, sharex=True)
    fig.patch.set_facecolor("#f2f1ed")
    axes[0].plot(frames, width, label="实际指间距（cm）", color="#53675b")
    axes[0].plot(frames, bowl_rise, label="碗相对初始高度（cm）", color="#ad6b43")
    axes[0].set_ylabel("厘米")
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].grid(alpha=0.2)
    axes[1].imshow(flags, interpolation="nearest", aspect="auto", origin="upper",
                   extent=(-0.5, len(frames)-0.5, 3.5, -0.5),
                   cmap=ListedColormap(["#e6e5df", "#3c7855"]), vmin=0, vmax=1)
    axes[1].set_yticks(range(4), ["左指垫", "右指垫", "左整个手指", "右整个手指"])
    axes[1].set_xlabel("原始观测帧号；浅色=未接触，绿色=接触")
    fig.suptitle("原示教的接触取证：闭合命令、实际开度和物体跟随分别核对", fontsize=15)
    fig.tight_layout()
    fig.savefig(output / "contact-timeline.png", dpi=150, facecolor=fig.get_facecolor())
    fig.savefig(output / "contact-timeline.svg", facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    """读取一条已对齐的接触NPZ和原图像，保存可复查时间图、全部原帧录像与代表性预览。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    metadata = json.loads(args.evidence.with_suffix(".json").read_text())
    if metadata["alignment"] != "robot_objects_success_exact_every_observation":
        raise ValueError("只展示已完成原轨迹逐帧对齐的证据。")
    args.out.mkdir(parents=True, exist_ok=True)
    final_video = args.out / "contact-evidence.mp4"
    if final_video.exists():
        raise ValueError("录像已存在，不能自动覆盖。")
    with np.load(args.evidence, allow_pickle=False) as data:
        evidence = {key: data[key] for key in data.files}
    with np.load(metadata["source"], allow_pickle=False) as source:
        images = source["images"]
        np.testing.assert_array_equal(source["states"], evidence["states"])
        np.testing.assert_array_equal(source["objects"], evidence["objects"])
    render_timeline(images, evidence, args.out)
    fonts = tuple(ImageFont.truetype(FONT, size) for size in (29, 23, 19))
    temporary = args.out / "contact-evidence.partial.mp4"
    writer = imageio.get_writer(temporary, fps=VIDEO_FPS, codec="libx264", quality=8,
                                pixelformat="yuv420p", macro_block_size=16, ffmpeg_log_level="error")
    try:
        first = video_frame(images, evidence, 0, metadata["task"], metadata["episode"], fonts)
        for _ in range(VIDEO_FPS):
            writer.append_data(first)
        for frame in range(len(images)):
            picture = video_frame(images, evidence, frame, metadata["task"], metadata["episode"], fonts)
            writer.append_data(picture)
        for _ in range(VIDEO_FPS):
            writer.append_data(picture)
    finally:
        writer.close()
    temporary.replace(final_video)
    both = np.flatnonzero(evidence["both_pads_contact"])
    preview_frame = int(both[len(both)//2]) if both.size else len(images)-1
    Image.fromarray(video_frame(images, evidence, preview_frame, metadata["task"], metadata["episode"], fonts)).save(
        args.out / "contact-preview.png")
    details = {
        "source_evidence": str(args.evidence), "source_demo": metadata["source"],
        "task": metadata["task"], "episode": metadata["episode"],
        "original_observation_count": len(images), "video_frames": len(images) + 2*VIDEO_FPS,
        "video_fps": VIDEO_FPS, "video_seconds": (len(images) + 2*VIDEO_FPS) / VIDEO_FPS,
        "labels_generated": False,
    }
    (args.out / "preview.json").write_text(json.dumps(details, ensure_ascii=False, indent=2)+chr(10))
    print(json.dumps(details, ensure_ascii=False))


if __name__ == "__main__":
    main()
