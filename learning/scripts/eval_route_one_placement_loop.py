"""从相同放盘起点接续已有首块，再用新观测连续规划，对比 7500 与 11500 步权重并输出 Windows 录像。"""

import argparse
import csv
import json
from collections import deque
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

from eval_route_one_closed_loop import EpisodeStart, Plan, RouteOneRunner, run_episode, save_episode
from eval_route_one_paired_grasp import (
    LAB, LEARNING, MODEL_RUN, REPLAY_ROOT, ReplayCase, RunLogger, cl, file_digest, restore_start,
)
from eval_route_one_placement_duration import FONT_PATH, VIDEO_FPS, paired_noise
from instruction import InstructionFeatures, encode_instructions
from route_one_subgoals import HISTORY_FRAMES
from wm_data import TASK_INDEX

BASELINE = LAB / "outputs/route-one/placement-goal-source-validated"
SINGLE_BLOCK = Path("/mnt/e/Research/Job/videos/2026-11-25_placement_duration/data")


def load_first_plan(path):
    """读取上一轮对应权重和案例的首块，确保本轮接续与已有单块试验一致。"""
    with np.load(path, allow_pickle=False) as trace:
        probabilities = trace["step_probabilities"]
        estimated_steps = int(probabilities.argmax()) + 1
        plan = Plan(
            trace["goal_features_used"], probabilities, estimated_steps,
            trace["actions"], trace["generated_visual_features"],
        )
        if len(plan.actions) != min(estimated_steps, 32):
            raise ValueError("The recorded first plan does not match its duration.")
        return plan, trace["states"][0], trace["objects"][0]


def restore_context(env, inits, case, records, first_plan):
    """恢复示教前缀，收集最后八帧实际观测及其已执行动作作为闭环起点。"""
    images, states = deque(maxlen=HISTORY_FRAMES), deque(maxlen=HISTORY_FRAMES)

    def remember(observation):
        """记录恢复前缀中的真实相机帧与机械臂状态，供历史窗口使用。"""
        images.append(cl.obs_image(observation))
        states.append(cl.state_from_obs(observation))

    observation = restore_start(env, inits, case, records, on_observation=remember)
    np.testing.assert_array_equal(
        np.stack(states), records["states"][case.start - HISTORY_FRAMES + 1:case.start + 1],
    )
    return EpisodeStart(
        observation=observation, images=list(images), states=list(states),
        actions=records["actions"][:case.start], first_plan=first_plan,
    )


def replay_panel(simulation, step):
    """取回合中指定控制步的画面，已结束一侧使用末帧并标注状态。"""
    recorder, plans, plan_log, checks, _, outcome = simulation
    index = min(step, len(recorder.act))
    plan_id = max(i for i, plan in enumerate(plan_log) if plan["start_step"] < max(1, index))
    return recorder, plan_log, index, plan_id, outcome


def video_frame(left, right, case, case_index, control_step):
    """把两份权重在同一控制步的画面、计划数和结果拼成对比帧。"""
    image = Image.new("RGB", (1152, 800), "#f2f1ed")
    draw = ImageDraw.Draw(image)
    title = ImageFont.truetype(FONT_PATH, 28)
    text = ImageFont.truetype(FONT_PATH, 23)
    small = ImageFont.truetype(FONT_PATH, 19)
    draw.text((32, 12), f"连续放盘测试    例 {case_index}/9    任务 {case.task}    示教 {case.episode}",
              font=title, fill="#20221f")
    draw.text((32, 54), "首块沿用上轮记录，随后按新观测继续规划；左右从同一个示教状态开始",
              font=small, fill="#454b43")
    for x, simulation, updates in ((32, left, 7500), (608, right, 11500)):
        recorder, plans, index, plan_id, outcome = replay_panel(simulation, control_step)
        plan = plans[plan_id]
        frame = Image.fromarray(np.asarray(recorder.img[index])).resize((512, 512), Image.Resampling.LANCZOS)
        draw.text((x, 90), f"训练到 {updates:,} 次的模型", font=text, fill="#20221f")
        draw.text((x, 121), f"当前第 {plan_id + 1} 个动作块，本块计划 {plan['planned_steps']} 步",
                  font=small, fill="#454b43")
        image.paste(frame, (x, 154))
        draw.rectangle((x-1, 153, x+512, 666), outline="#9fa79c", width=1)
        draw.text((x, 676), f"累计执行 {index} 步，上限 300 步", font=text, fill="#20221f")
        if index == len(recorder.act):
            if outcome == "task_success":
                status, color = "环境放盘条件已达标，回合结束", "#1d6a42"
            else:
                status, color = "达到本轮执行上限，尚未达标", "#8c3434"
            draw.rectangle((x+12, 164, x+382, 206), fill="#262d27")
            draw.text((x+22, 172), "本回合已结束，定格显示", font=small, fill="white")
        elif plan["source"] == "saved_first_plan":
            status, color = "执行上轮保存的第一个动作块", "#575f56"
        elif plan["reason"] == "camera_bowl_not_following":
            status, color = "相机提示碗没跟手，已重新规划", "#985b1c"
        else:
            status, color = "前一块结束后，已用新观测重新规划", "#575f56"
        draw.text((x, 713), status, font=small, fill=color)
    draw.text((32, 763), "半速播放 · 每块最多执行 8 步就检查 · 达标按环境接触和位置规则判定",
              font=small, fill="#454b43")
    return np.asarray(image)


def append_episode_video(writer, simulations, case, case_index, preview):
    """为一个案例写入两模型并排录像，并保存指定预览帧。"""
    first = video_frame(*simulations, case, case_index, 0)
    for _ in range(VIDEO_FPS):
        writer.append_data(first)
    max_steps = max(len(item[0].act) for item in simulations)
    for control_step in range(1, max_steps + 1):
        picture = video_frame(*simulations, case, case_index, control_step)
        writer.append_data(picture)
    for _ in range(VIDEO_FPS):
        writer.append_data(picture)
    if not preview.exists():
        Image.fromarray(picture).save(preview)
    return max_steps + 2 * VIDEO_FPS


def summarize(rows):
    """按权重汇总连续执行的放盘结果、后续规划次数和短动作块数量。"""
    result = {}
    for update in (7500, 11500):
        group = [row for row in rows if row["checkpoint"] == update]
        result[str(update)] = {
            "cases": len(group),
            "environment_successes": sum(row["task_success"] for row in group),
            "single_block_successes": sum(row["single_block_success"] for row in group),
            "recovered_single_block_failures": sum(
                bool(row["task_success"] and not row["single_block_success"]) for row in group
            ),
            "lost_single_block_successes": sum(
                bool(row["single_block_success"] and not row["task_success"]) for row in group
            ),
            "steps": sum(row["steps"] for row in group),
            "live_plans": sum(row["live_plans"] for row in group),
            "one_or_two_step_plans": sum(row["one_or_two_step_plans"] for row in group),
            "camera_replans": sum(row["camera_replans"] for row in group),
        }
    return result


def main():
    """执行九个既有放盘起点的连续反馈对照，保存原始轨迹、统计和 Windows 录像。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--single-block", type=Path, default=SINGLE_BLOCK)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    args.video_dir.mkdir(parents=True, exist_ok=True)
    source = json.loads((args.baseline / "protocol.json").read_text(encoding="utf-8"))
    single_protocol = json.loads((args.single_block / "protocol.json").read_text(encoding="utf-8"))
    if source["cases"] != single_protocol["cases"]:
        raise ValueError("The continuous and single-block comparisons use different starts.")
    cases = [ReplayCase(**item) for item in source["cases"]]
    if len(cases) != 9:
        raise ValueError("The approved placement comparison has nine starts.")
    with (args.single_block / "results.csv").open(newline="", encoding="utf-8-sig") as stream:
        single_scores = {
            (int(row["task"]), int(row["episode"]), int(row["checkpoint"])): row
            for row in csv.DictReader(stream)
        }
    labels = MODEL_RUN / "subgoals.csv"
    if file_digest(labels) != source["labels_sha256"]:
        raise ValueError("Placement labels changed after the reference comparison.")
    task_config = yaml.safe_load((LEARNING / "configs/tasks.yaml").read_text(encoding="utf-8"))
    tasks = tuple(TASK_INDEX)
    text = encode_instructions([task_config["tasks"][task]["language_dataset"] for task in tasks])
    runners = {}
    for filename in ("best.pt", "latest.pt"):
        path = MODEL_RUN / filename
        if file_digest(path) != source["checkpoint_sha256"][filename]:
            raise ValueError("The checkpoint changed after the recorded first blocks.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        runners[checkpoint["step"]] = RouteOneRunner(checkpoint, text.tokens.size(-1), args.device, "cap")
    _, continuation_generator = paired_noise(
        cases, args.baseline, args.device, source["seed"], return_generator=True,
    )
    continuation_state = continuation_generator.get_state()
    protocol = {
        "source": str(args.baseline), "recorded_first_blocks": str(args.single_block),
        "cases": source["cases"], "checkpoint_sha256": source["checkpoint_sha256"],
        "seed": source["seed"], "eval": runners[7500].config["eval"],
        "start": "restore actual demonstration prefix and its last eight camera/proprioceptive observations",
        "first_plan": "reuse the corresponding recorded self-estimated plan",
        "continuation": "live images, robot observations and executed actions; same existing controller",
        "continuation_noise": "seed stream after all prior paired baseline and extension noise",
        "video_fps": VIDEO_FPS, "simulation_hz": 20, "playback_speed": 0.5,
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    monitor = RunLogger(
        "route-one/placement-continuous-video", total=18, unit="回合",
        group="路线一评估", meta={"output": str(args.out), "video": str(args.video_dir)},
    )
    video = args.video_dir / "placement_closed_loop.mp4"
    temporary = args.video_dir / "placement_closed_loop.partial.mp4"
    writer = imageio.get_writer(
        temporary, fps=VIDEO_FPS, codec="libx264", quality=8, pixelformat="yuv420p",
        macro_block_size=16, ffmpeg_log_level="error",
    )
    env, inits, current_task = None, None, None
    rows, index_rows, video_frames = [], [], 0
    try:
        with (args.out / "episodes.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            row_writer = None
            for case_index, case in enumerate(cases, start=1):
                if current_task != case.task:
                    if env is not None:
                        env.close()
                    env, inits = cl.make_env(case.task)
                    current_task = case.task
                with np.load(REPLAY_ROOT / case.replay, allow_pickle=False) as replay:
                    records = {key: replay[key] for key in ("actions", "states", "objects")}
                simulations = []
                task_index = TASK_INDEX[case.task]
                instruction = InstructionFeatures(
                    text.tokens[task_index:task_index+1].to(args.device),
                    text.mask[task_index:task_index+1].to(args.device),
                )
                for update, runner in runners.items():
                    stem = f"task{case.task}-ep{case.episode}-{update}"
                    recorded_plan = args.single_block / f"{stem}-estimated_steps.npz"
                    first_plan, prior_state, prior_objects = load_first_plan(recorded_plan)
                    context = restore_context(env, inits, case, records, first_plan)
                    np.testing.assert_array_equal(cl.state_from_obs(context.observation), prior_state)
                    np.testing.assert_array_equal(
                        np.stack([context.observation[key] for key in
                                  ("akita_black_bowl_1_pos", "akita_black_bowl_2_pos", "plate_1_pos",
                                   "glazed_rim_porcelain_ramekin_1_pos", "cookies_1_pos")]),
                        prior_objects,
                    )
                    generator = torch.Generator(device=args.device)
                    generator.set_state(continuation_state)

                    def on_check(control_steps, plan_count, decision):
                        """记录检查时的任务、权重、控制步和规划判断到监视服务。"""
                        monitor.update_meta(task=case.task, episode=case.episode, checkpoint=update,
                                            control_steps=control_steps, plans=plan_count, decision=decision)

                    simulation = run_episode(
                        env, inits[case.init], case.layout_seed, runner, instruction, generator, on_check,
                        start_context=context,
                    )
                    simulations.append(simulation)
                    recorder, plans, plan_log, checks, heights, outcome = simulation
                    row = save_episode(
                        args.out, case.task, case.init, case.layout_seed, case.layout_in_training,
                        simulation, stem=stem,
                        startup_history_images=np.asarray(context.images, dtype=np.uint8),
                        startup_history_states=np.asarray(context.states),
                        startup_history_actions=context.actions[-HISTORY_FRAMES+1:],
                        continuation_rng_state=continuation_state.cpu().numpy(),
                    )
                    row.update({
                        "episode": case.episode, "checkpoint": update, "start_frame": case.start,
                        "single_block_success": int(single_scores[case.task, case.episode, update]["task_success"]),
                        "first_plan_steps": len(first_plan.actions),
                        "live_plans": sum(plan["source"] == "live_observation" for plan in plan_log),
                        "one_or_two_step_plans": sum(plan["planned_steps"] <= 2 for plan in plan_log),
                    })
                    if row_writer is None:
                        row_writer = csv.DictWriter(stream, fieldnames=list(row))
                        row_writer.writeheader()
                    row_writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    monitor.log(len(rows), {
                        "success": row["task_success"], "control_steps": row["steps"],
                        "live_plans": row["live_plans"],
                    }, note=f"ep {case.episode}, checkpoint {update}: {outcome}")
                    print(json.dumps(row), flush=True)
                start_seconds = video_frames / VIDEO_FPS
                video_frames += append_episode_video(
                    writer, simulations, case, case_index, args.video_dir / "preview.png",
                )
                index_rows.append({
                    "case_index": case_index, "task": case.task, "episode": case.episode,
                    "video_start_seconds": start_seconds, "video_end_seconds": video_frames / VIDEO_FPS,
                    "7500_success": rows[-2]["task_success"], "11500_success": rows[-1]["task_success"],
                    "7500_steps": rows[-2]["steps"], "11500_steps": rows[-1]["steps"],
                })
                print(f"Recorded case {case_index}/9, video to {video_frames / VIDEO_FPS:.1f}s", flush=True)
        writer.close()
        temporary.replace(video)
        summary = summarize(rows)
        summary["video"] = {"file": str(video), "frames": video_frames, "seconds": video_frames / VIDEO_FPS}
        (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        with (args.video_dir / "video_index.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            index_writer = csv.DictWriter(stream, fieldnames=list(index_rows[0]))
            index_writer.writeheader()
            index_writer.writerows(index_rows)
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
