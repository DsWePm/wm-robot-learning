"""把已完成的小判断器首训与挑战结果绘成曲线和Windows核验录像，不运行仿真、优化或更改分类门槛。"""

import argparse
import csv
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/mnt/c/Windows/Fonts/msyh.ttc"
FPS = 10


def read_scores(path):
    """读取离线逐帧分数与接触审计CSV，维持原始观测顺序。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return rows, np.asarray([float(row["holding_score"]) for row in rows])


def plot_training(model_run, output):
    """画实际训练与逐示教开发BCE，标出选中轮次和早停点，不把开发集称为独立测试。"""
    history = json.loads((model_run / "history.json").read_text())
    summary = json.loads((model_run / "summary.json").read_text())
    fig, ax = plt.subplots(figsize=(10, 4.4), constrained_layout=True)
    epochs = [row["epoch"] for row in history]
    ax.plot(epochs, [row["train_bce"] for row in history], label="训练示教 BCE", color="#28695d", marker=".")
    ax.plot(epochs, [row["val_bce"] for row in history], label="开发示教 BCE", color="#b85c38", marker=".")
    ax.axvline(summary["best_epoch"], color="#77776d", linestyle="--", label=f"保留第{summary['best_epoch']}轮")
    ax.set(xlabel="训练轮次", ylabel="逐示教等权 BCE（越低越好）",
           title=f"独立持物判断器：第{summary['best_epoch']}轮最好，第{summary['last_epoch']}轮结束")
    ax.grid(alpha=0.2); ax.legend()
    fig.savefig(output / "training.png", dpi=160)
    plt.close(fig)


def plot_challenge(challenge, output):
    """画全部十回合分数，红色仅表示明确空手却高分报拿着，灰色表示物理标签不明确。"""
    records = json.loads((challenge / "episode-order.json").read_text())
    fig, axes = plt.subplots(5, 2, figsize=(13, 14), constrained_layout=True)
    for ax, record in zip(axes.flat, records):
        stem = Path(record["file"]).stem
        rows, scores = read_scores(challenge / (stem + ".predictions.csv"))
        y = np.asarray([int(row["label"]) for row in rows])
        frames = np.arange(len(y))
        ax.fill_between(frames, 0, 1, where=y < 0, color="#d9d8d1", alpha=0.65, transform=ax.get_xaxis_transform())
        ax.plot(frames, scores, color="#275e63", linewidth=1.5, label="拿着分数")
        wrong = (y == 0) & (scores >= 0.9)
        ax.scatter(frames[wrong], scores[wrong], color="#b74038", s=8, label="空手却报拿着")
        ax.axhline(0.9, color="#b74038", linestyle="--", alpha=0.55)
        ax.axhline(0.1, color="#77776d", linestyle="--", alpha=0.55)
        ax.set(ylim=(-0.03, 1.03), xlabel="实际控制步／观测帧", ylabel="拿着分数",
               title=f"任务{record['task']}／起点{record['initial_state']}：明确误报{wrong.sum()}帧")
        ax.grid(alpha=0.2)
    axes.flat[0].legend(loc="center right", fontsize=8)
    fig.suptitle("既有9,000次模型十回合开发挑战：0.1／0.9仅为离线示例门槛，未接管控制", fontsize=15)
    fig.savefig(output / "challenge-all.png", dpi=135)
    plt.close(fig)


def annotated_frame(image, rows, scores, physical, frame, record, fonts, best_epoch):
    """把原相机画面、过去动作、物理证据及同帧分数放在一起，避免把命令当成抓住事实。"""
    title, text, small = fonts
    row, score = rows[frame], scores[frame]
    label = int(row["label"])
    wrong = label == 0 and score >= 0.9
    color = "#ad3833" if wrong else "#276759"
    canvas = Image.new("RGB", (1152, 864), "#f2f1ed")
    draw = ImageDraw.Draw(canvas)
    draw.text((26, 18), f"持物判断器核验  任务{record['task']}／起点{record['initial_state']}", font=title, fill="#222a27")
    draw.text((26, 65), f"9,000次模型旧执行；判断器第{best_epoch}轮；只分析，不接管控制", font=small, fill="#535b54")
    draw.text((26, 110), f"观测帧 {frame}/{len(rows)-1}   原时间 {frame/20:.2f}秒（录像半速）", font=text, fill="#222a27")
    canvas.paste(Image.fromarray(image).resize((512, 512), Image.Resampling.LANCZOS), (26, 162))
    draw.text((570, 164), f"“拿着碗”的分数：{score:.3f}", font=title, fill=color)
    decision = "拿着" if score >= 0.9 else "没拿着" if score <= 0.1 else "证据不足"
    truth = {1: "明确拿着", 0: "明确没拿着", -1: "物理证据处于灰区"}[label]
    lines = [
        f"按示例门槛的输出：{decision}",
        f"过去三帧物理标签：{truth}",
        f"当前全夹爪接触碗：{'有' if row['any_gripper_contact']=='True' else '无'}",
        f"当前双手指接触碗：{'有' if row['both_fingers_contact']=='True' else '无'}",
        f"当前碗接触桌／盘等：{'有' if row['outside_contact']=='True' else '无'}",
    ]
    if frame:
        previous = physical["actions"][frame - 1, 6]
        lines.append("上一条夹爪命令：" + ("合爪" if previous > 0 else "松爪"))
    else:
        lines.append("上一条夹爪命令：当前尚未执行")
    width = abs(physical["states"][frame, 6] - physical["states"][frame, 7]) * 100
    lines.append(f"实际两手指开距：{width:.2f}厘米")
    for i, line in enumerate(lines):
        draw.text((570, 225 + i * 47), line, font=text, fill="#303b32")
    draw.text((570, 581), "错误：空手却高分报拿着" if wrong else "灰区不计算分类对错" if label < 0 else "核对物理标签与输出",
              font=text, fill=color)
    draw.text((570, 626), "分数尚未校准；0.1／0.9没有部署", font=small, fill="#666a61")
    left, top, right, bottom = 65, 720, 1110, 820
    for threshold in (0.1, 0.9):
        y = bottom - threshold * (bottom - top)
        draw.line((left, y, right, y), fill="#bdbeb4", width=1)
    points = [(left + i * (right-left)/(len(scores)-1), bottom - p*(bottom-top)) for i, p in enumerate(scores)]
    draw.line(points, fill="#517e77", width=2)
    x = points[frame][0]
    draw.line((x, top-8, x, bottom+5), fill=color, width=3)
    draw.text((26, 680), "全回合拿着分数；竖线为当前画面", font=small, fill="#535b54")
    return np.asarray(canvas)


def render_failure(challenge, record, output, fonts, best_epoch):
    """为已存在的失败回合保存全部原帧录像与一张明确误判预览，不追加任何仿真动作。"""
    stem = Path(record["file"]).stem
    rows, scores = read_scores(challenge / (stem + ".predictions.csv"))
    with np.load(record["source"], allow_pickle=False) as z:
        images = z["images"]
        physical = {key: z[key] for key in ("states", "actions")}
    path = output / (stem + "-judge.mp4")
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(".partial.mp4")
    writer = imageio.get_writer(temporary, fps=FPS, codec="libx264", quality=8,
                               pixelformat="yuv420p", macro_block_size=16, ffmpeg_log_level="error")
    try:
        for frame in range(len(images)):
            writer.append_data(annotated_frame(images[frame], rows, scores, physical, frame, record, fonts, best_epoch))
    finally:
        writer.close()
    temporary.replace(path)
    wrong = np.flatnonzero(np.asarray([int(r["label"]) == 0 for r in rows]) & (scores >= 0.9))
    preview = int(wrong[np.argmax(scores[wrong])]) if len(wrong) else len(images)-1
    Image.fromarray(annotated_frame(images[preview], rows, scores, physical, preview, record, fonts, best_epoch)).save(
        output / (stem + "-preview.png"))
    reader = imageio.get_reader(path)
    decoded = sum(1 for _ in reader)
    reader.close()
    if decoded != len(images):
        raise ValueError("导出录像丢帧。")
    return {"video": path.name, "original_frames": len(images), "decoded_frames": decoded,
            "fps": FPS, "seconds": len(images)/FPS, "preview_frame": preview}


def main():
    """只处理已完成结果，将录像写到Windows指定目录，完整解码验证导出。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-run", type=Path, required=True)
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    plot_training(args.model_run, args.out)
    plot_challenge(args.challenge, args.out)
    records = json.loads((args.challenge / "episode-order.json").read_text())
    fonts = tuple(ImageFont.truetype(FONT, size) for size in (28, 22, 19))
    details = []
    for record in records:
        if record["stop_reason"] != "stable_withdrawal":
            details.append(render_failure(args.challenge, record, args.out, fonts,
                                          json.loads((args.model_run / "summary.json").read_text())["best_epoch"]))
    (args.out / "video-audit.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + chr(10))
    print(json.dumps(details, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
