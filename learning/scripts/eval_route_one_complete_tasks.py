"""从训练未见的完整任务起点对比9000与13000次权重，验收实际松爪撤离并保存Windows并排录像。"""

import argparse
import csv
import hashlib
import html
import json
import shutil
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

from eval_route_one_closed_loop import (
    LAB, LEARNING, RouteOneRunner, run_episode, save_episode, release_evidence,
    training_start_ids, CAMERA_PROBE, PROBE_REFERENCE,
)
from eval_route_one_placement_duration import FONT_PATH, VIDEO_FPS
from instruction import InstructionFeatures, encode_instructions
from prepare_route_one_subgoals import load_release_criteria
from collect_branches import OBJ_KEYS
from joint_data import MANIFEST
from run_monitor import RunLogger
from train_route_one import file_digest
import closed_loop as cl


def write_json(path, value):
    """先写临时文件再替换，避免网页读取到一半的协议或结果。"""
    draft = path.with_suffix(path.suffix + ".tmp")
    draft.write_text(json.dumps(value, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    draft.replace(path)


def score_completion(simulation, criteria):
    """用实际轨迹独立汇总抓起、放盘、松爪和撤离证据，不把命令当动作完成。"""
    recorder, _, _, _, _, outcome = simulation
    evidence = release_evidence(recorder, criteria)
    releases = [p.frame for p in evidence.candidates if "gripper_released" in p.reasons]
    withdrawals = [p.frame for p in evidence.candidates if "stable_withdrawal" in p.reasons]
    complete = outcome == "stable_withdrawal"
    if complete != bool(withdrawals):
        raise AssertionError("整回合终点与独立核验的稳定撤离证据不一致。")
    return {
        "task_success": int(complete), "full_task_success": int(complete),
        "environment_success_ever": int(any(recorder.succ)),
        "environment_success_final": int(recorder.succ[-1]),
        "actual_release_confirmed": int(bool(releases)),
        "safe_withdrawal_confirmed": int(bool(withdrawals)),
        "first_environment_success_step": next((i for i, x in enumerate(recorder.succ) if x), None),
        "first_release_step": min(releases) if releases else None,
        "first_withdrawal_step": min(withdrawals) if withdrawals else None,
        "final_gripper_width_cm": float(abs(recorder.state[-1][6] - recorder.state[-1][7]) * 100),
    }, {"candidates": [asdict(p) for p in evidence.candidates], "events": list(evidence.events),
        "terminal": outcome, "future_after_termination_observed": False}


def summarize(rows):
    """按两份权重报告完整成功与各中间环节，不把环境首次成功当作完整任务成功。"""
    result = {}
    for update in (9000, 13000):
        group = [row for row in rows if row["checkpoint"] == update]
        result[str(update)] = {
            "episodes": len(group),
            "full_successes": sum(row["full_task_success"] for row in group),
            "environment_successes": sum(row["environment_success_ever"] for row in group),
            "lifted": sum(row["first_confirmed_lift_step"] is not None for row in group),
            "actual_releases": sum(row["actual_release_confirmed"] for row in group),
            "safe_withdrawals": sum(row["safe_withdrawal_confirmed"] for row in group),
            "steps": sum(row["steps"] for row in group),
            "camera_replans": sum(row["camera_replans"] for row in group),
            "short_one_or_two_step_plans": sum(row["one_or_two_step_plans"] for row in group),
        }
    return result


def comparison_frame(simulations, scores, case_number, task, init, control_step, fonts):
    """在相同步号并排展示真实相机、实际开距、环境标记及完整验收结果。"""
    canvas = Image.new("RGB", (1152, 864), "#f2f1ed")
    draw = ImageDraw.Draw(canvas)
    title, text, small = fonts
    draw.text((30, 12), f"完整任务对照  {case_number}/10    任务{task}  起点{init}", font=title, fill="#20221f")
    draw.text((30, 54), "从任务开始执行；模型自己预测目标与动作；放进盘后继续检查实际松爪和撤离",
              font=small, fill="#454b43")
    for x, simulation, row in zip((30, 608), simulations, scores):
        recorder, _, plans, _, _, outcome = simulation
        index = min(control_step, len(recorder.act))
        draw.text((x, 92), f"训练到{row['checkpoint']:,}次的权重", font=text, fill="#20221f")
        draw.text((x, 126), f"执行{index}/300步   环境放盘：{'是' if recorder.succ[index] else '否'}",
                  font=small, fill="#454b43")
        picture = Image.fromarray(recorder.img[index]).resize((512, 512), Image.Resampling.LANCZOS)
        canvas.paste(picture, (x, 162))
        width = abs(recorder.state[index][6] - recorder.state[index][7]) * 100
        draw.text((x, 685), f"实际指间距 {width:.2f} cm", font=text, fill="#20221f")
        labels = []
        for key, label in (("first_release_step", "实际松爪"), ("first_withdrawal_step", "安全撤离")):
            when = row[key]
            labels.append(label + ("：已确认" if when is not None and index >= when else "：未确认"))
        draw.text((x, 724), "   ".join(labels), font=small, fill="#454b43")
        if index == len(recorder.act):
            status = "完整任务完成，回合结束" if row["full_task_success"] else "300步内未完整完成"
            color = "#1d6a42" if row["full_task_success"] else "#8c3434"
            draw.text((x, 762), status, font=text, fill=color)
            draw.rectangle((x + 10, 172, x + 420, 210), fill="#262d27")
            draw.text((x + 18, 178), "回合已结束；此后画面为定格", font=small, fill="white")
        else:
            draw.text((x, 762), "继续自主执行，最多每8步读取新观测", font=small, fill="#454b43")
    draw.text((30, 822), "半速播放；完成只表示截至终点已观测满足判据；没有额外补动作或未来稳定性保证。",
              font=small, fill="#454b43")
    return np.asarray(canvas)


def write_case_video(writer, simulations, rows, case_number, task, init, fonts, preview):
    """把同一起点两回合逐步写入总录像；短回合结束后仅在视频中定格，不推进仿真。"""
    first = comparison_frame(simulations, rows, case_number, task, init, 0, fonts)
    for _ in range(VIDEO_FPS):
        writer.append_data(first)
    maximum = max(len(simulation[0].act) for simulation in simulations)
    for index in range(1, maximum + 1):
        frame = comparison_frame(simulations, rows, case_number, task, init, index, fonts)
        writer.append_data(frame)
    for _ in range(VIDEO_FPS):
        writer.append_data(frame)
    Image.fromarray(frame).save(preview)
    return maximum + 2 * VIDEO_FPS


def write_index(directory, index_rows):
    """生成Windows本地录像索引，按任务起点直接跳到对应对照段落。"""
    links = []
    for row in index_rows:
        label = f"任务{row['task']} 起点{row['init']}：9000次={row['success_9000']}，13000次={row['success_13000']}"
        links.append(f'<li><a href="comparison.mp4#t={row["start_seconds"]:.1f}">{html.escape(label)}</a></li>')
    body = ('<!doctype html><meta charset="utf-8"><title>完整任务对照</title>'
            '<style>body{max-width:1100px;margin:40px auto;background:#f2f1ed;color:#20221f;font:18px sans-serif}'
            'video{width:100%}li{margin:12px 0}</style><h1>9000与13000次完整任务对照</h1>'
            '<p>两个任务各5个训练未见起点，两模型各10回合；完整成功要求放盘、实际松爪与稳定撤离。</p>'
            '<video controls preload="metadata" src="comparison.mp4"></video><ul>' + "".join(links) + "</ul>")
    (directory / "index.html").write_text(body, encoding="utf-8")


def main():
    """核对用户批准的样本与权重，运行20回合并记录协议、轨迹、逐步证据和Windows录像。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--model-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    args.video_dir.mkdir(parents=True, exist_ok=False)
    specification = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cases = [(int(t), int(i)) for t, ids in specification["starts"].items() for i in ids]
    if len(cases) != 10 or len(set(cases)) != 10 or sorted(t for t, _ in cases) != [34] * 5 + [38] * 5:
        raise ValueError("本轮必须恰好两个任务各五个唯一完整起点。")
    seen = training_start_ids()
    if any(case in seen for case in cases):
        raise ValueError("本轮批准使用的完整起点不得在训练示教出现过。")
    criteria_path = args.model_run / "release-criteria.yaml"
    criteria = load_release_criteria(criteria_path)
    labels = args.model_run / "subgoals.csv"
    tasks = [34, 38]
    task_config = yaml.safe_load((LEARNING / "configs/tasks.yaml").read_text(encoding="utf-8"))
    sentences = [task_config["tasks"][t]["language_dataset"] for t in tasks]
    text = encode_instructions(sentences)
    runners, weights = {}, {}
    reference_snapshot = None
    for update, filename in specification["checkpoints"].items():
        update = int(update)
        path = args.model_run / filename
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        if checkpoint["step"] != update or checkpoint["snapshot"]["labels_sha256"] != file_digest(labels):
            raise ValueError("模型更新数或完整示教标签摘要不匹配。")
        if checkpoint["snapshot"]["replay_manifest_sha256"] != file_digest(MANIFEST):
            raise ValueError("当前示教白名单与训练时不一致。")
        if reference_snapshot is not None and checkpoint["snapshot"] != reference_snapshot:
            raise ValueError("两份权重必须来自同一训练配置与标签版本。")
        reference_snapshot = checkpoint["snapshot"]
        runner = RouteOneRunner(checkpoint, text.tokens.size(-1), args.device, "cap")
        if runner.config["eval"] != {"flow_iterations": 10, "control_steps_per_check": 8, "max_steps_per_episode": 300}:
            raise ValueError("生成与控制设置必须保持本轮已批准配方。")
        runners[update] = runner
        weights[str(update)] = {"path": str(path), "sha256": file_digest(path)}
        del checkpoint
    if set(runners) != {9000, 13000}:
        raise ValueError("本轮只对比9000次与13000次权重。")
    protocol = {
        "authorization": "用户确认20回合完整任务对照，并确认替换4个训练重叠起点。",
        "cases": [{"task": t, "init": i, "layout_seed": cl.layout_seed(t, i),
                   "init_seen_in_training": False} for t, i in cases],
        "checkpoints": weights, "labels_sha256": file_digest(labels),
        "manifest_sha256": file_digest(MANIFEST), "instructions": dict(zip(tasks, sentences)),
        "release_criteria": asdict(criteria), "release_criteria_sha256": file_digest(criteria_path),
        "generation_and_control": runners[9000].config["eval"], "seed": 7,
        "start": "完整环境初始状态；没有示教前缀、真实未来目标、真实未来步数或真实动作。",
        "over_32": "先生成前32步，仍最多执行8步后读新观测。",
        "completion": "每个实际控制步核验已确认的松爪撤离条件；首次环境放盘不终止；完整完成或300步上限终止。",
        "privileged_state": "仅用于验收和记录；不进入目标、长度、动作模型或相机重算判断。",
        "paired_noise": "每回合从相同seed7噪声流开始；两模型自行选长度，形状分歧后不声称逐次噪声完全相同。",
        "later_stability": "核对截至回合终点已观测轨迹，不额外保持、不预测未观测未来。",
        "camera_probe": str(CAMERA_PROBE), "probe_reference": str(PROBE_REFERENCE),
        "video_fps": VIDEO_FPS, "simulation_hz": 20, "playback_speed": 0.5,
    }
    write_json(args.out / "protocol.json", protocol)
    shutil.copy2(args.config, args.out / "eval-config.yaml")
    monitor = RunLogger(f"route-one/{args.out.name}", 20, unit="回合", group="路线一评估",
                        meta={"output": str(args.out), "video": str(args.video_dir),
                              "protocol": "complete_release_withdrawal", "checkpoints": [9000, 13000]})
    fonts = tuple(ImageFont.truetype(FONT_PATH, size) for size in (28, 23, 19))
    temporary = args.video_dir / "comparison.partial.mp4"
    writer = imageio.get_writer(temporary, fps=VIDEO_FPS, codec="libx264", quality=8,
                                pixelformat="yuv420p", macro_block_size=16, ffmpeg_log_level="error")
    rows, index_rows, video_frames = [], [], 0
    env, initials, current_task = None, None, None
    try:
        with (args.out / "episodes.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            csv_writer = None
            for case_number, (task, init) in enumerate(cases, 1):
                if task != current_task:
                    if env is not None:
                        env.close()
                    env, initials = cl.make_env(task)
                    current_task = task
                if not 0 <= init < len(initials):
                    raise ValueError("批准的起点编号超出官方初始状态列表。")
                ti = tasks.index(task)
                instruction = InstructionFeatures(text.tokens[ti:ti+1].to(args.device),
                                                  text.mask[ti:ti+1].to(args.device))
                simulations, pair_rows, first_state, first_objects = [], [], None, None
                for update in (9000, 13000):
                    print(f"Starting task={task} init={init} checkpoint={update}", flush=True)

                    def on_check(control_steps, plans, decision):
                        """在检查点显示正在测试的起点、权重、执行步数和控制判断。"""
                        monitor.update_meta(task=task, initial_state=init, checkpoint=update,
                                            control_steps=control_steps, plans=plans, decision=decision)

                    generator = torch.Generator(device=args.device).manual_seed(protocol["seed"])
                    simulation = run_episode(env, initials[init], cl.layout_seed(task, init),
                                             runners[update], instruction, generator, on_check,
                                             completion_criteria=criteria)
                    recorder, _, plan_log, _, _, _ = simulation
                    if recorder.succ[0]:
                        raise ValueError("完整任务起点已经满足环境放盘条件。")
                    if first_state is None:
                        first_state, first_objects = recorder.state[0].copy(), recorder.obj[0].copy()
                    else:
                        np.testing.assert_array_equal(recorder.state[0], first_state)
                        np.testing.assert_array_equal(recorder.obj[0], first_objects)
                    stem = f"task{task}-init{init}-{update}"
                    row = save_episode(args.out, task, init, cl.layout_seed(task, init), False,
                                       simulation, stem=stem, checkpoint=np.int64(update))
                    score, completion = score_completion(simulation, criteria)
                    row.update(score)
                    row.update({"checkpoint": update, "one_or_two_step_plans": sum(
                        plan["planned_steps"] <= 2 for plan in plan_log),
                        "first_image_sha256": hashlib.sha256(recorder.img[0].tobytes()).hexdigest(),
                        "completion_evidence": stem + ".completion.json"})
                    write_json(args.out / row["completion_evidence"], completion)
                    if csv_writer is None:
                        csv_writer = csv.DictWriter(stream, fieldnames=list(row))
                        csv_writer.writeheader()
                    csv_writer.writerow(row)
                    stream.flush()
                    rows.append(row)
                    pair_rows.append(row)
                    simulations.append(simulation)
                    write_json(args.out / "partial-summary.json", summarize(rows))
                    monitor.log(len(rows), {"full_task_success": row["full_task_success"],
                                           "environment_success": row["environment_success_ever"],
                                           "actual_release": row["actual_release_confirmed"],
                                           "safe_withdrawal": row["safe_withdrawal_confirmed"],
                                           "steps": row["steps"]}, note=stem + ": " + row["stop_reason"])
                    print(json.dumps(row, ensure_ascii=False), flush=True)
                start = video_frames / VIDEO_FPS
                video_frames += write_case_video(writer, simulations, pair_rows, case_number, task, init,
                                                 fonts, args.video_dir / f"task{task}-init{init}.png")
                index_rows.append({"task": task, "init": init, "start_seconds": start,
                                   "end_seconds": video_frames / VIDEO_FPS,
                                   "success_9000": pair_rows[0]["full_task_success"],
                                   "success_13000": pair_rows[1]["full_task_success"]})
                write_json(args.video_dir / "video-index.json", index_rows)
                print(f"Video recorded for case {case_number}/10", flush=True)
        writer.close()
        video = args.video_dir / "comparison.mp4"
        temporary.replace(video)
        summary = summarize(rows)
        summary["video"] = {"file": str(video), "frames": video_frames, "seconds": video_frames / VIDEO_FPS}
        summary["paired"] = {
            "both_complete": sum(r["success_9000"] and r["success_13000"] for r in index_rows),
            "9000_only": sum(r["success_9000"] and not r["success_13000"] for r in index_rows),
            "13000_only": sum(r["success_13000"] and not r["success_9000"] for r in index_rows),
            "neither_complete": sum(not r["success_9000"] and not r["success_13000"] for r in index_rows),
        }
        write_json(args.out / "summary.json", summary)
        write_index(args.video_dir, index_rows)
        for name in ("protocol.json", "episodes.csv", "summary.json", "eval-config.yaml"):
            shutil.copy2(args.out / name, args.video_dir / name)
        monitor.finish("done", summary=summary)
        print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    except BaseException as error:
        writer.close()
        monitor.finish("failed", summary={"completed": len(rows), "error": str(error)})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    main()
