"""按原53条示教和9000次10回合的保存动作补采腕部相机，逐帧核对物理轨迹，只改变观察视角。"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
import multiprocessing
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
import closed_loop as cl
from holding_data import file_digest, write_json
from run_monitor import RunLogger
from collect_holding_contacts import compare_frame, replay_origins


def make_wrist_env(task):
    """创建与原任务一致的环境，仅将渲染相机从agentview改成robot0_eye_in_hand。"""
    from libero.libero import benchmark
    from libero.libero.envs import OffScreenRenderEnv
    suite = benchmark.get_benchmark_dict()["libero_spatial"](task_order_index=0)
    sid = cl.SUITE_ID[task]
    if suite.get_task(sid).name != cl.TASK_NAME[task]:
        raise ValueError("任务名称与原配置不一致。")
    env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(sid),
                             camera_heights=256, camera_widths=256, camera_names=["robot0_eye_in_hand"])
    env.seed(0); env.reset()
    env.env.horizon = 100000
    names = [env.env.sim.model.camera_id2name(i) for i in range(env.env.sim.model.ncam)]
    if "robot0_eye_in_hand" not in names:
        env.close()
        raise ValueError(f"仿真没有腕部相机：{names}")
    return env, suite.get_task_init_states(sid), names


def angle_preview(source, wrist_images, record, path):
    """在Windows保存同一轨迹三时刻的固定／腕部视角对照，供人工核对画面方向与遮挡。"""
    with np.load(source, allow_pickle=False) as z:
        fixed = z["images"]
    canvas = Image.new("RGB", (816, 660), "#f2f1ed")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype("/mnt/c/Windows/Fonts/msyh.ttc", 20)
    frames = [0, len(wrist_images)//2, len(wrist_images)-1]
    draw.text((12, 8), f"任务{record['task']}：同一真实轨迹；上排固定相机，下排腕部相机", font=font, fill="#253a32")
    for column, frame in enumerate(frames):
        x = 12 + 268 * column
        draw.text((x, 47), f"观测帧 {frame}", font=font, fill="#253a32")
        canvas.paste(Image.fromarray(fixed[frame]), (x, 80))
        canvas.paste(Image.fromarray(wrist_images[frame]), (x, 355))
    draw.text((12, 626), "原动作／状态逐帧相同；当前只补采视角，没有改变主模型控制。", font=font, fill="#535b54")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def replay_one(env, initial, record, root, preview_dir):
    """完整执行一条原动作序列，只要机械臂、物体或环境标记错位就报错，绝不放宽容差。"""
    source = Path(record["original_source"])
    with np.load(source, allow_pickle=False) as z:
        reference = {key: z[key] for key in ("states", "objects", "success", "actions", "obj_keys")}
        if "checkpoint" in z.files:
            reference["checkpoint"] = z["checkpoint"]
    frames = len(reference["states"])
    if reference["actions"].shape != (frames-1, 7):
        raise ValueError("原动作数量与观测帧不一致。")
    observation = cl.reset_to(env, initial, record["layout_seed"])
    images = []
    for frame in range(frames):
        if frame:
            observation, _, _, _ = env.step(reference["actions"][frame-1].astype(np.float64))
            env.env.done = False
        compare_frame(env.env, observation, reference, frame, reference["obj_keys"].tolist())
        image = np.ascontiguousarray(observation["robot0_eye_in_hand_image"][::-1, ::-1])
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError("腕部图像尺寸或类型与既有编码器不匹配。")
        images.append(image)
    images = np.asarray(images)
    directory = root / record["kind"]
    directory.mkdir(exist_ok=True)
    output = directory / record["file"]
    np.savez_compressed(output, images=images, **reference)
    result = {**record, "source": str(output), "source_sha256": file_digest(output),
              "original_source_sha256": file_digest(source), "frames": frames,
              "actions": frames-1, "alignment_exact": True, "camera": "robot0_eye_in_hand"}
    write_json(output.with_suffix(".json"), result)
    if record["first_in_task"]:
        angle_preview(source, images, record, preview_dir / f"task{record['task']}-angle-preview.png")
    return result


def replay_task(task, records, root, preview_dir):
    """每任务独立进程与随机状态，两个任务并行补采；并行数不改变数据或实验配方。"""
    env, initials, cameras = make_wrist_env(task)
    rows = []
    progress = root / f"task{task}-progress.json"
    try:
        for number, record in enumerate(records, 1):
            rows.append(replay_one(env, initials[record["initial_state"]], record, root, preview_dir))
            write_json(progress, {"processed": number, "expected": len(records), "rows": rows, "cameras": cameras})
            print(f"Wrist task={task} {number}/{len(records)} {record['file']}", flush=True)
    finally:
        env.close()
    return rows


def approved_records(config):
    """列出原53示教和已有10回合，不新增起点、扰动、动作或持物标签。"""
    origins = replay_origins()
    labels_dir = Path(config["data"]["labels"])
    labels = json.loads((labels_dir / "manifest.json").read_text())
    records = []
    for row in labels["rows"]:
        task, episode = row["task"], row["episode"]
        init, seed = origins[task, episode]
        records.append({"kind": "demonstrations", "split": row["split"], "task": task, "episode": episode,
                        "initial_state": init, "layout_seed": seed, "file": row["file"],
                        "original_source": row["source"], "original_evidence": row["evidence"]})
    evidence = Path(config["original_challenge_evidence"])
    manifest = json.loads((evidence / "manifest.json").read_text())
    for row in manifest["rows"]:
        records.append({"kind": "challenge", "split": "development_challenge", "task": row["task"],
                        "initial_state": row["initial_state"], "layout_seed": row["layout_seed"],
                        "file": row["file"], "original_source": row["source"],
                        "original_evidence": str(evidence / row["file"]), "stop_reason": row["stop_reason"]})
    if len(records) != 63 or sum(r["kind"] == "demonstrations" for r in records) != 53:
        raise ValueError("腕部对照必须保留同53＋10条轨迹。")
    seen_task = set()
    for record in records:
        record["first_in_task"] = record["task"] not in seen_task
        seen_task.add(record["task"])
    return records


def main():
    """启动单次固定范围的腕部补采，并为原挑战接触建立不改真值的腕部图像引用。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    args.out.mkdir(parents=True, exist_ok=False)
    records = approved_records(config)
    write_json(args.out / "protocol.json", {
        "authorization": "用户2026-11-26要求切换机械臂腕部相机试一下；其余网络、标签与训练配方沿用已批准首版。",
        "camera": "robot0_eye_in_hand", "resolution": [256, 256], "image_rotation": "180 degrees as existing observation convention",
        "scope": "same 53 demonstrations and same saved ten 9000 policy trajectories; no new actions",
        "alignment": "exact robot/objects/success at every observation", "records": records,
        "source_sha256": file_digest(Path(__file__)), "configuration_sha256": file_digest(args.config),
        "main_policy_camera_changed": False, "holding_labels_changed": False,
    })
    monitor = RunLogger("holding-camera/" + args.out.name, 63, unit="条轨迹", group="持物判断器数据",
                        meta={"output": str(args.out), "camera": "robot0_eye_in_hand", "workers": 2})
    started, rows = time.perf_counter(), []
    try:
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as executor:
            futures = {executor.submit(replay_task, task, [r for r in records if r["task"] == task],
                                       args.out, args.preview_dir): task for task in (34, 38)}
            pending = set(futures)
            while pending:
                completed = {future for future in pending if future.done()}
                for future in completed:
                    rows.extend(future.result())
                pending -= completed
                progress = []
                for task in (34, 38):
                    p = args.out / f"task{task}-progress.json"
                    if p.exists():
                        progress.append(json.loads(p.read_text())["processed"])
                monitor.progress(sum(progress))
                if pending:
                    time.sleep(1)
        rows.sort(key=lambda r: (r["kind"], r["task"], r.get("episode", r["initial_state"])))
        evidence_dir = Path(config["challenge"]["evidence"])
        evidence_dir.mkdir(parents=True, exist_ok=False)
        challenge_rows = []
        for row in rows:
            if row["kind"] != "challenge":
                continue
            original = Path(row["original_evidence"])
            metadata = json.loads(original.with_suffix(".json").read_text())
            shutil.copy2(original, evidence_dir / row["file"])
            metadata.update(source=row["source"], source_sha256=row["source_sha256"], camera="robot0_eye_in_hand",
                            original_fixed_view_source=row["original_source"],
                            original_fixed_view_source_sha256=row["original_source_sha256"],
                            original_contact_evidence=str(original),
                            original_contact_evidence_sha256=file_digest(original))
            write_json(evidence_dir / Path(row["file"]).with_suffix(".json"), metadata)
            challenge_rows.append(metadata)
        write_json(evidence_dir / "manifest.json", {"episodes": 10, "all_exact": True,
                                                   "camera": "robot0_eye_in_hand", "rows": challenge_rows})
        summary = {"episodes": len(rows), "frames": sum(r["frames"] for r in rows),
                   "actions": sum(r["actions"] for r in rows), "all_exact": True, "rows": rows,
                   "seconds": time.perf_counter()-started, "contact_labels_changed": False}
        write_json(args.out / "manifest.json", summary)
        monitor.finish("done", summary={k: v for k, v in summary.items() if k != "rows"})
        print(json.dumps({k: v for k, v in summary.items() if k != "rows"}), flush=True)
    except BaseException as error:
        write_json(args.out / "error.json", {"error": str(error)})
        monitor.finish("failed", summary={"error": str(error)})
        raise


if __name__ == "__main__":
    main()
