"""固定已有目标并复用噪声，比较示教步数和模型自估步数生成的单个放盘动作块。"""

import argparse
import csv
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from eval_route_one_paired_grasp import (
    LAB, MODEL_RUN, REPLAY_ROOT, ReplayCase, RunLogger, build_model,
    cl, execute_block, file_digest, load_samplers, sample_joint_flow,
)
from eval_route_one_placement_goals import measured_placement
from route_one_subgoals import MAX_CHUNK_STEPS
from world_model import A_DIM, F_DIM, N_CELLS

BASELINE = LAB / "outputs/route-one/placement-goal-source-validated"
VIDEO_FPS = 10
FONT_PATH = "/mnt/c/Windows/Fonts/msyh.ttc"


def comparison_frame(left, right, info, control_step):
    """把相同步数下的示教长度与自估长度录像并排排版，注明结束或冻结状态。"""
    canvas = Image.new("RGB", (1152, 800), "#f2f1ed")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT_PATH, 28)
    text = ImageFont.truetype(FONT_PATH, 23)
    small = ImageFont.truetype(FONT_PATH, 19)
    draw.text((32, 12), f"放盘步数对照    模型训练到 {info['checkpoint']:,} 次", font=title, fill="#20221f")
    draw.text(
        (32, 53), f"例 {info['case_index']}/9    任务 {info['task']}    示教 {info['episode']}    同一起点、同一自产目标",
        font=small, fill="#454b43",
    )
    for x, panel, heading, duration in (
        (32, left, "示教原来走过的步数", f"{info['demonstrated_steps']} 步"),
        (608, right, "模型自己估计的步数",
         f"{info['estimated_class']} 步，执行 {info['generated_steps']} 步"),
    ):
        total = len(panel["images"]) - 1
        index = min(control_step, total)
        picture = Image.fromarray(np.asarray(panel["images"][index])).resize((512, 512), Image.Resampling.LANCZOS)
        draw.text((x, 88), heading, font=text, fill="#20221f")
        draw.text((x, 118), duration, font=small, fill="#454b43")
        canvas.paste(picture, (x, 154))
        draw.rectangle((x-1, 153, x+512, 666), outline="#9fa79c", width=1)
        draw.text((x, 678), f"控制步 {index}/{total}", font=text, fill="#20221f")
        if bool(panel["success"][index]):
            status, color = "这一帧环境达标", "#1d6a42"
        elif np.any(panel["success"][:index+1]):
            status, color = "这一帧未达标，此前曾达标", "#985b1c"
        elif index == total:
            status, color = "本段结束，尚未达到环境条件", "#8c3434"
        else:
            status, color = "这一帧尚未达标", "#575f56"
        draw.text((x, 713), status, font=small, fill=color)
        if index == total:
            draw.rectangle((x + 12, 164, x + 340, 206), fill="#262d27")
            draw.text((x + 22, 172), "本段已结束，定格显示", font=small, fill="white")
    draw.text(
        (32, 763), "半速播放 · 达标标记按环境接触和位置判定 · 起点由示教恢复 · 左右按控制步对齐",
        font=small, fill="#454b43",
    )
    return np.asarray(canvas)


def append_comparison(writer, left, right, info, preview_path):
    """向比较录像写入起始停留和逐控制步画面。"""
    first = comparison_frame(left, right, info, 0)
    for _ in range(VIDEO_FPS):
        writer.append_data(first)
    steps = max(len(left["images"]), len(right["images"])) - 1
    for control_step in range(1, steps + 1):
        picture = comparison_frame(left, right, info, control_step)
        writer.append_data(picture)
    for _ in range(VIDEO_FPS):
        writer.append_data(picture)
    if not preview_path.exists():
        Image.fromarray(picture).save(preview_path)
    return steps + 2 * VIDEO_FPS


def paired_noise(cases, directory, device, seed, *, return_generator=False):
    """复用上一轮配对噪声，较长动作块沿同一随机流补足；可返回续接随机状态。"""
    generator = torch.Generator(device=device).manual_seed(seed)
    noise = {}
    for case in cases:
        length = case.true_steps
        visual = torch.randn(1, length, N_CELLS, F_DIM, device=device, generator=generator)
        actions = torch.randn(1, length, A_DIM, device=device, generator=generator)
        trace = directory / f"task{case.task}-ep{case.episode}-7500-predicted_goal.npz"
        with np.load(trace, allow_pickle=False) as baseline:
            np.testing.assert_array_equal(visual[0].cpu().numpy(), baseline["initial_visual_noise"])
            np.testing.assert_array_equal(actions[0].cpu().numpy(), baseline["initial_action_noise"])
        noise[case.task, case.episode] = (visual, actions)
    for case in cases:
        visual, actions = noise[case.task, case.episode]
        extra = MAX_CHUNK_STEPS - case.true_steps
        visual_extra = torch.randn(1, extra, N_CELLS, F_DIM, device=device, generator=generator)
        action_extra = torch.randn(1, extra, A_DIM, device=device, generator=generator)
        noise[case.task, case.episode] = (
            torch.cat((visual, visual_extra), dim=1), torch.cat((actions, action_extra), dim=1),
        )
    if return_generator:
        return noise, generator
    return noise


@torch.inference_mode()
def generate_plan(model, val, case, baseline, normalizer, noise, iterations):
    """固定所选目标，用模型估计长度重新生成动作块，并保留与旧计划可比的初始噪声。"""
    batch = val.batch(np.asarray([case.window]), packed=True)
    goal = torch.as_tensor(baseline["goal_features_used"][None], device=val.dev)
    with torch.autocast("cuda", dtype=torch.float16, enabled=val.dev == "cuda"):
        history = model.encode_observation_batch(batch)
        probabilities = model.predict_steps(history, goal).float().softmax(-1)[0]
        estimate = int(probabilities.argmax()) + 1
        length = min(estimate, MAX_CHUNK_STEPS)
        requested_noise = noise[0][:, :length], noise[1][:, :length]
        generated = sample_joint_flow(
            model, history, goal_features=goal,
            chunk_steps=torch.tensor([length], dtype=torch.long, device=val.dev),
            iterations=iterations, noise=requested_noise,
        )
    raw = generated.actions[0].float().cpu().numpy()
    visual = generated.visual[0].float().cpu().numpy()
    if not (np.isfinite(raw).all() and np.isfinite(visual).all()):
        raise FloatingPointError("The duration-conditioned plan contains non-finite values.")
    actions = np.clip(raw * normalizer.a_std + normalizer.a_mean, -1, 1)
    actions[:, 6] = np.where(raw[:, 6] > 0, 1.0, -1.0)
    return estimate, actions, {
        "generated_actions_raw": raw, "generated_visual_features": visual,
        "goal_features_used": baseline["goal_features_used"],
        "step_probabilities": probabilities.cpu().numpy(),
        "initial_visual_noise": requested_noise[0][0].cpu().numpy(),
        "initial_action_noise": requested_noise[1][0].cpu().numpy(),
    }


def summary_for(rows):
    """按权重汇总单块是否曾触发以及末帧是否满足放盘条件。"""
    summary = {}
    for checkpoint in sorted({row["checkpoint"] for row in rows}):
        group = [row for row in rows if row["checkpoint"] == checkpoint]
        summary[str(checkpoint)] = {
            "cases": len(group),
            "baseline_reached": sum(row["baseline_task_success"] for row in group),
            "estimated_reached": sum(row["task_success"] for row in group),
            "baseline_final": sum(row["baseline_final_task_success"] for row in group),
            "estimated_final": sum(row["final_task_success"] for row in group),
            "became_successful": sum(bool(row["task_success"] and not row["baseline_task_success"]) for row in group),
            "lost_success": sum(bool(row["baseline_task_success"] and not row["task_success"]) for row in group),
        }
    return summary


def main():
    """复原同一批放盘起点，执行两种长度的配对单块并输出 Windows 对比录像和明细。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    args.video_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads((args.baseline / "protocol.json").read_text(encoding="utf-8"))
    cases = [ReplayCase(**record) for record in source["cases"]]
    if len(cases) != 9:
        raise ValueError("The approved comparison uses nine valid placement starts.")
    labels = MODEL_RUN / "subgoals.csv"
    if file_digest(labels) != source["labels_sha256"]:
        raise ValueError("Placement labels have changed since the baseline.")
    _, val, norm, _ = load_samplers(labels, args.device)
    models = []
    for filename in ("best.pt", "latest.pt"):
        path = MODEL_RUN / filename
        if file_digest(path) != source["checkpoint_sha256"][filename]:
            raise ValueError(f"The compared checkpoint has changed: {filename}.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        for name, value in norm.state_dict().items():
            if not np.array_equal(value, checkpoint["normalizer"][name]):
                raise ValueError("The checkpoint and replay normalizations differ.")
        model = build_model(checkpoint["snapshot"]["config"], val, args.device)
        model.load_state_dict(checkpoint["model"], strict=True)
        models.append((checkpoint["step"], model.eval()))
    noise = paired_noise(cases, args.baseline, args.device, source["seed"])
    protocol = {
        "baseline": str(args.baseline), "cases": source["cases"],
        "conditions": "same predicted goal; demonstrated duration versus estimated duration",
        "over_32": "generate 32 steps", "flow_iterations": source["flow_iterations"], "seed": source["seed"],
        "noise": "exact baseline prefix; additional values continue the verified seed stream",
        "video_fps": VIDEO_FPS, "simulation_hz": 20, "playback_speed": 0.5,
        "checkpoint_sha256": source["checkpoint_sha256"], "labels_sha256": source["labels_sha256"],
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    monitor = RunLogger(
        "route-one/placement-duration-video", total=len(cases) * len(models), unit="段",
        group="路线一评估", meta={"output": str(args.out), "video": str(args.video_dir)},
    )
    final_video = args.video_dir / "placement_duration_comparison.mp4"
    temporary_video = args.video_dir / "placement_duration_comparison.partial.mp4"
    writer = imageio.get_writer(
        temporary_video, fps=VIDEO_FPS, codec="libx264", quality=8, pixelformat="yuv420p",
        macro_block_size=16, ffmpeg_log_level="error",
    )
    env, inits, current_task = None, None, None
    rows = []
    frames_written = 0
    try:
        with (args.out / "results.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            csv_writer = None
            for case_index, case in enumerate(cases, start=1):
                if case.task != current_task:
                    if env is not None:
                        env.close()
                    env, inits = cl.make_env(case.task)
                    current_task = case.task
                with np.load(REPLAY_ROOT / case.replay, allow_pickle=False) as replay:
                    records = {name: replay[name] for name in ("actions", "states", "objects", "success")}
                for update, model in models:
                    baseline_path = args.baseline / f"task{case.task}-ep{case.episode}-{update}-predicted_goal.npz"
                    with np.load(baseline_path, allow_pickle=False) as baseline:
                        estimate, actions, extra = generate_plan(
                            model, val, case, baseline, norm, noise[case.task, case.episode], source["flow_iterations"],
                        )
                        recorder = execute_block(env, inits, case, records, actions)
                        for actual, name in ((recorder.state[0], "states"), (recorder.obj[0], "objects")):
                            np.testing.assert_array_equal(actual, baseline[name][0])
                        filename = f"task{case.task}-ep{case.episode}-{update}-estimated_steps.npz"
                        recorder.save(args.out / filename, **extra)
                        outcome = measured_placement(recorder, records, case)
                        row = {
                            "case_index": case_index, "task": case.task, "episode": case.episode,
                            "checkpoint": update, "start_frame": case.start, "target_frame": case.target,
                            "demonstrated_steps": case.true_steps,
                            "estimated_class": "超过32" if estimate > MAX_CHUNK_STEPS else estimate,
                            "generated_steps": len(actions),
                            "baseline_task_success": int(baseline["success"][1:].any()),
                            "baseline_final_task_success": int(baseline["success"][-1]),
                            **outcome,
                            "video_start_seconds": frames_written / VIDEO_FPS,
                            "trace": filename,
                        }
                        left = {"images": baseline["images"], "success": baseline["success"]}
                        right = {"images": recorder.img, "success": np.asarray(recorder.succ)}
                        frames_written += append_comparison(
                            writer, left, right, row, args.video_dir / "preview.png",
                        )
                        row["video_end_seconds"] = frames_written / VIDEO_FPS
                    if csv_writer is None:
                        csv_writer = csv.DictWriter(stream, fieldnames=list(row))
                        csv_writer.writeheader()
                    csv_writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    monitor.log(len(rows), {
                        "baseline_reached": row["baseline_task_success"],
                        "estimated_reached": row["task_success"],
                        "estimated_final": row["final_task_success"],
                    }, note=f"ep {case.episode}, update {update}, estimated {estimate}")
                    print(
                        f"ep {case.episode} model {update}: demo {case.true_steps}, estimate {estimate}, "
                        f"executed {len(actions)}, reached={row['task_success']}, "
                        f"last={row['final_task_success']}; video to {row['video_end_seconds']:.1f}s",
                        flush=True,
                    )
        writer.close()
        temporary_video.replace(final_video)
        summary = summary_for(rows)
        summary["video"] = {"file": str(final_video), "frames": frames_written, "seconds": frames_written / VIDEO_FPS}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with (args.video_dir / "video_index.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            index_writer = csv.DictWriter(stream, fieldnames=(
                "checkpoint", "episode", "demonstrated_steps", "estimated_class", "generated_steps",
                "video_start_seconds", "video_end_seconds", "baseline_task_success", "task_success",
                "baseline_final_task_success", "final_task_success",
            ), extrasaction="ignore")
            index_writer.writeheader()
            index_writer.writerows(rows)
        monitor.finish("done", summary=summary)
        print(json.dumps(summary, indent=2), flush=True)
    except BaseException as error:
        writer.close()
        monitor.finish("failed", summary={"completed": len(rows), "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
