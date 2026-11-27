"""读取已批准的完整示教回放，生成覆盖全部有效动作的目标与步数标签，以及可选的选帧预览。"""

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))

from joint_data import MANIFEST
from route_one_subgoals import (
    MAX_CHUNK_STEPS, SUBGOAL_FIELDS, SubgoalCriteria, ReleaseCriteria,
    select_subgoals, select_release_subgoals, merge_subgoal_candidates,
)


REPLAY_ROOT = LEARNING.parent / "wm-robot-lab/outputs/d4-branches"
TARGET_OBJECTS = {
    "34": ("akita_black_bowl_1_pos", "plate_1_pos"),
    "38": ("akita_black_bowl_1_pos", "plate_1_pos"),
}


def replay_labels(record, replay_root, criteria, preview_dir, *, release_criteria=None, release_audit=None):
    """按中间目标、可选松爪撤离目标和末帧生成全部动作监督。

    release_criteria 必须由显式配置提供；release_audit 可收集逐条证据，缺证据不删动作。
    """
    task, episode = record["task"], record["episode"]
    if record["split"] not in {"train", "val"} or (record["kind"], record["name"]) != ("replay", "replay"):
        raise ValueError("Expected an original demonstration in the approved train/val replay list.")
    if task not in TARGET_OBJECTS:
        raise ValueError(f"No target-object mapping for task {task}.")
    replay_path = replay_root / task / f"ep{int(episode):04d}" / "replay.npz"

    with np.load(replay_path, allow_pickle=False) as replay:
        states = replay["states"]
        objects = replay["objects"]
        success = replay["success"]
        actions = replay["actions"]
        keys = replay["obj_keys"].tolist()
        length = int(record["length"])
        if len(states) != length or replay["actions"].shape != (length - 1, 7):
            raise ValueError(f"Replay frames and actions no longer match the manifest: {replay_path}.")
        bowl_key, plate_key = TARGET_OBJECTS[task]
        candidates = select_subgoals(
            hand_xyz=states[:, :3],
            bowl_xyz=objects[:, keys.index(bowl_key)],
            plate_xyz=objects[:, keys.index(plate_key)],
            success=success,
            criteria=criteria,
        )
        if release_criteria is not None:
            # 夹爪命令与实际开度分别传入，不能把命令直接当作技能完成。
            selected = select_release_subgoals(
                hand_xyz=states[:, :3],
                bowl_xyz=objects[:, keys.index(bowl_key)],
                plate_xyz=objects[:, keys.index(plate_key)],
                success=success,
                gripper_widths=np.abs(states[:, 6] - states[:, 7]),
                gripper_commands=actions[:, 6],
                criteria=release_criteria,
            )
            candidates = merge_subgoal_candidates(candidates, selected.candidates)
            if release_audit is not None:
                release_audit.append({
                    "split": record["split"], "task": int(task), "episode": int(episode),
                    "frames": length,
                    "release_frames": [point.frame for point in selected.candidates
                                       if "gripper_released" in point.reasons],
                    "withdraw_frames": [point.frame for point in selected.candidates
                                        if "stable_withdrawal" in point.reasons],
                    "events": list(selected.events),
                })
        # 先检查分段终点；即使环境早已成功，也必须覆盖到最后一次真实观测。
        frames = [candidate.frame for candidate in candidates]
        if (
            not frames or frames[-1] != length - 1
            or any(frame < 0 or frame >= length for frame in frames)
            or any(left >= right for left, right in zip(frames, frames[1:]))
        ):
            raise ValueError("目标帧必须严格递增，并以完整示教末帧结束。")
        if preview_dir is not None:
            write_preview(
                preview_dir / f"task{task}-ep{episode}.png",
                replay["images"], candidates, criteria,
            )

    start = 0
    for candidate in candidates:
        goal = candidate.frame
        evidence = {
            **candidate.evidence,
            "gripper_opening_m": float(abs(states[goal, 6] - states[goal, 7])),
        }
        for frame in range(start, goal):
            remaining = goal - frame
            yield {
                "split": record["split"],
                "task": task,
                "episode": episode,
                "replay_row": record["row"],
                "start_frame": frame,
                "goal_frame": goal,
                "remaining_steps": remaining,
                "chunk_steps": min(remaining, MAX_CHUNK_STEPS),
                "goal_reasons": ", ".join(candidate.reasons),
                "goal_evidence": json.dumps(evidence),
            }
        # 起点若恰好等于当前目标帧，就配对到下一个已确认目标。
        start = goal


def write_preview(path, images, candidates, criteria):
    """输出每个目标前、当前和后面的真实相机图，并用中文显示技能与帧号。"""
    height, width = images.shape[1:3]
    row_height = height + 68
    sheet = Image.new("RGB", (width * 3, row_height * len(candidates)), "#f2f1ed")
    draw = ImageDraw.Draw(sheet)
    font_path = next((font for font in (
        Path("/mnt/c/Windows/Fonts/msyh.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ) if font.exists()), None)
    font = ImageFont.truetype(str(font_path), 16) if font_path else ImageFont.load_default()
    titles = {
        "hand_approaches_bowl": "手接近碗", "bowl_rises_with_hand": "碗随手抬起",
        "bowl_approaches_plate": "碗靠近盘子", "task_success": "环境条件满足",
        "demonstration_end": "完整示教末帧", "gripper_released": "实际松爪完成",
        "stable_withdrawal": "安全撤离完成",
    }
    for row, candidate in enumerate(candidates):
        goal = candidate.frame
        top = row * row_height
        title = "、".join(titles.get(reason, reason) for reason in candidate.reasons)
        draw.text((5, top + 5), f"目标帧 {goal}：{title}", font=font, fill="#202739")
        frames = (
            max(0, goal - criteria.comparison_steps), goal,
            min(len(images) - 1, goal + criteria.confirmation_steps),
        )
        for column, frame in enumerate(frames):
            x = column * width
            sheet.paste(Image.fromarray(images[frame]), (x, top + 30))
            label = ("之前", "目标", "之后")[column]
            draw.text((x + 5, top + height + 35), f"{label}：实际第 {frame} 帧", font=font, fill="#202739")
        draw.rectangle((width, top + 29, 2 * width - 1, top + 30 + height), outline="#405cdb", width=2)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".png", delete=False) as output:
        draft = Path(output.name)
    try:
        sheet.save(draft)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def write_labels(path, rows):
    """通过临时文件原子写入目标索引 CSV，避免留下半份标签。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, newline="", encoding="utf-8", delete=False) as output:
        draft = Path(output.name)
        try:
            writer = csv.DictWriter(output, fieldnames=SUBGOAL_FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            output.flush()
            draft.replace(path)
        finally:
            draft.unlink(missing_ok=True)


def load_release_criteria(path):
    """读取用户明确确认的独立配置，不提供未经确认的默认判据。"""
    if path is None:
        return None
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("release"), dict):
        raise ValueError("松爪配置必须提供 release 判据字段。")
    return ReleaseCriteria(**raw["release"])


def main():
    """读取已批准清单与选帧阈值，生成训练标签和选帧预览。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", type=Path, default=MANIFEST, help="Approved successful replay list.")
    parser.add_argument("--replay-root", type=Path, default=REPLAY_ROOT)
    parser.add_argument("--output", type=Path, required=True, help="Write the subgoal training CSV here.")
    parser.add_argument("--preview-dir", type=Path, help="Optionally write one contact sheet per replay.")
    parser.add_argument("--comparison-steps", type=int, required=True, help="Frames in the earlier baseline.")
    parser.add_argument("--confirmation-steps", type=int, required=True, help="Consecutive frames confirming a change.")
    parser.add_argument("--approach-gain-m", type=float, required=True, help="Minimum decrease in hand-to-bowl distance.")
    parser.add_argument("--stationary-bowl-m", type=float, required=True, help="Maximum bowl movement during hand approach.")
    parser.add_argument("--lift-gain-m", type=float, required=True, help="Minimum upward movement of both hand and bowl.")
    parser.add_argument("--carried-bowl-drift-m", type=float, required=True, help="Maximum change in bowl position relative to hand during lift.")
    parser.add_argument("--plate-gain-m", type=float, required=True, help="Minimum decrease in horizontal bowl-to-plate distance.")
    parser.add_argument("--release-config", type=Path, help="启用用户确认的实际松爪与安全撤离判据。")
    parser.add_argument("--release-audit", type=Path, help="保存逐示教完成证据和未确认原因。")
    args = parser.parse_args()
    release_criteria = load_release_criteria(args.release_config)
    if args.release_audit and release_criteria is None:
        parser.error("--release-audit 需要同时提供 --release-config。")
    criteria = SubgoalCriteria(
        comparison_steps=args.comparison_steps,
        confirmation_steps=args.confirmation_steps,
        approach_gain_m=args.approach_gain_m,
        stationary_bowl_m=args.stationary_bowl_m,
        lift_gain_m=args.lift_gain_m,
        carried_bowl_drift_m=args.carried_bowl_drift_m,
        plate_gain_m=args.plate_gain_m,
    )

    if args.replays.resolve() == args.output.resolve():
        parser.error("--output must be a separate file from the approved replay list.")
    if args.release_audit and args.release_audit.resolve() in {
        args.output.resolve(), args.replays.resolve(),
    }:
        parser.error("证据 JSON 不能覆盖训练标签或原始示教白名单。")
    if args.release_config and args.output.resolve() == args.release_config.resolve():
        parser.error("训练标签不能覆盖松爪判据配置。")
    with args.replays.open(newline="", encoding="utf-8-sig") as source:
        replays = list(csv.DictReader(source))
    identifiers = {(record["task"], record["episode"]) for record in replays}
    if not replays or len(identifiers) != len(replays):
        parser.error("The replay list must contain distinct demonstrations.")

    release_audit = []
    rows = [
        example
        for record in replays
        for example in replay_labels(
            record, args.replay_root, criteria, args.preview_dir,
            release_criteria=release_criteria, release_audit=release_audit,
        )
    ]
    if not rows:
        parser.error("No training start precedes a confirmed goal in these replays.")
    write_labels(args.output, rows)
    if args.release_audit:
        args.release_audit.parent.mkdir(parents=True, exist_ok=True)
        args.release_audit.write_text(json.dumps({
            "criteria": asdict(release_criteria),
            "release_config": str(args.release_config.resolve()),
            "release_config_sha256": hashlib.sha256(args.release_config.read_bytes()).hexdigest(),
            "replay_manifest_sha256": hashlib.sha256(args.replays.read_bytes()).hexdigest(),
            "labels_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
            "replays": release_audit,
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rows)} start/goal pairs from {len(replays)} replays: {args.output}")


if __name__ == "__main__":
    main()
