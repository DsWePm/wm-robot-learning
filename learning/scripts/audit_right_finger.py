"""从旧 9000 与新 30000 回合复核左右指接触、手部位置和历史画面，不启动模型、仿真或训练。"""

import argparse
import csv
import hashlib
import io
import json
import sys
from importlib.util import find_spec
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from holding_labels import causal_holding_labels

LAB = LEARNING.parent / "wm-robot-lab"
OUTPUTS = LAB / "outputs"
OLD = OUTPUTS / "route-one/release-withdraw-validation-20261125"
NEW = OUTPUTS / "route-one/evaluation-fresh-stage-one-20261211"
EVIDENCE = OUTPUTS / "holding-contact-evidence/20261126-9000-challenge"
WRIST = OUTPUTS / "holding-camera/20261126-wrist/challenge"
REPORT = LEARNING / "reports/fresh-restart-20261211/adamw-5000"
PAIRS = ((34, 10), (34, 14), (34, 17), (38, 19))


def sha(path):
    """对已经保存的文件计算摘要，避免误用其他回合的接触记录。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def first(mask):
    """返回最早成立的观测帧，整段没有发生时留空。"""
    return int(np.argmax(mask)) if np.any(mask) else None


def load_arrays(path, keys=None):
    """按需读取已有数组，不为几何计算加载整段图像。"""
    with np.load(path, allow_pickle=False) as stored:
        return {key: stored[key] for key in (keys or stored.files)}


def read_pair_member(task, init, version):
    """核对原执行、接触组和真值标注；只在旧模型中使用当时另存的接触补采结果。"""
    stem = f"task{task}-init{init}-9000"
    run = f"development_normal-task{task}-init{init}-add30000"
    path = OLD / f"{stem}.npz" if version == 9000 else NEW / f"{run}.npz"
    audit = EVIDENCE / f"{stem}.npz" if version == 9000 else NEW / f"{run}-contact-audit.npz"
    meta = json.loads((EVIDENCE / f"{stem}.json").read_text())
    if version == 9000:
        assert sha(path) == meta["source_sha256"] and sha(audit) == meta["evidence_sha256"]
    arrays = load_arrays(audit)
    assert arrays["obj_keys"][0] == "akita_black_bowl_1_pos"
    with np.load(path, allow_pickle=False) as trace:
        for key in ("states", "objects", "obj_keys", "success", "actions"):
            np.testing.assert_array_equal(arrays[key], trace[key].astype(arrays[key].dtype))
        # 控制指令按已执行前缀对照，避免把重算后丢弃的动作也计入分析。
        offset = executed = 0
        plans = json.loads(path.with_suffix(".json").read_text())["plans"]
        for plan, size in zip(plans, trace["plan_lengths"], strict=True):
            n = plan["executed_steps"]
            assert plan["start_step"] == executed and 0 < n <= size
            np.testing.assert_array_equal(trace["actions"][executed:executed+n],
                                          trace["planned_actions"][offset:offset+n])
            executed += n
            offset += int(size)
        assert executed == len(arrays["actions"])
    table = arrays["geom_names"].tolist()
    frames = np.repeat(np.arange(len(arrays["states"])), np.diff(arrays["contact_offsets"]))
    for key in ("target", "left_finger", "right_finger", "left_pad", "right_pad"):
        ids = meta["geometry_ids"][key]
        assert {table[i] for i in ids} == set(meta["geometry_groups"][key])
        if key != "target":
            touch = np.isin(arrays["target_contact_geom_pairs"], ids).any(axis=1)
            actual = np.bincount(frames[touch], minlength=len(arrays["states"])) > 0
            np.testing.assert_array_equal(actual, arrays[f"{key}_contact"])
    labels = causal_holding_labels(arrays, meta)["labels"]
    if version == 30000:
        np.testing.assert_array_equal(labels, arrays["holding_labels"])
    return arrays, labels, path


def pad_geometry():
    """读取随实验环境安装的 Panda 夹爪几何，使用机器人末端坐标轴和 grip_site 的记录原点。"""
    lib = Path(find_spec("robosuite").origin).parent
    tree = ElementTree.parse(lib / "models/assets/grippers/panda_gripper.xml")
    hand = tree.find(".//body[@name='right_gripper']")
    grip = hand.find("body[@name='eef']")
    origin = np.fromstring(grip.get("pos"), sep=" ")
    assert grip.find("site[@name='grip_site']").get("pos") == "0 0 0"
    rotation = Rotation.from_quat(np.roll(np.fromstring(hand.get("quat"), sep=" "), -1))
    offsets = []
    for side in ("leftfinger", "rightfinger"):
        finger = hand.find(f"body[@name='{side}']")
        rot = rotation * Rotation.from_quat(np.roll(np.fromstring(finger.get("quat"), sep=" "), -1))
        np.testing.assert_allclose(rot.as_matrix(), np.eye(3), atol=1e-12)
        assert finger.find("joint").get("axis") == "0 1 0"
        tip = finger.find("body")
        pad = tip.find("geom")
        off = rotation.apply(np.fromstring(finger.get("pos"), sep=" ")) - origin
        offsets.append(off + np.fromstring(tip.get("pos"), sep=" ") + np.fromstring(pad.get("pos"), sep=" "))
        assert pad.get("type") == "box" and pad.get("quat") == "0 0 0 1"
        assert pad.get("size") == "0.008 0.004 0.008"
    return np.asarray(offsets), np.fromstring(pad.get("size"), sep=" ")


def geometry(z, offsets, half_size):
    """从末端位姿和实际两指位置重建指垫中心，用旧回合真实接触点核验坐标变换。"""
    states = z["states"]
    rotation = Rotation.from_rotvec(states[:, 3:6])
    bowl = z["objects"][:, 0]
    relative_pads, residuals = [], []
    for index, offset in enumerate(offsets):
        local = np.broadcast_to(offset, (len(states), 3)).copy()
        local[:, 1] += states[:, 6+index]
        world = states[:, :3] + rotation.apply(local)
        relative_pads.append(world - bowl)
        if "target_contact_position_m" not in z:
            continue
        pad_id = z["geom_names"].tolist().index(f"gripper0_finger{index+1}_pad_collision")
        matched = (z["target_contact_geom_pairs"] == pad_id).any(axis=1)
        frame_ids = np.repeat(np.arange(len(states)), np.diff(z["contact_offsets"]))[matched]
        if len(frame_ids):
            diff = z["target_contact_position_m"][matched] - world[frame_ids]
            absolute = np.abs(rotation[frame_ids].inv().apply(diff))
            residuals.extend(np.maximum(absolute - half_size, 0).max(axis=1) * 1000)
    return np.array(relative_pads) * 1000, residuals


def contact_plan(path, frame):
    """按控制步查找产生右指首次接触的已执行动作和所属计划，附上接触后的第一次控制检查。"""
    record = json.loads(path.with_suffix(".json").read_text())
    plan, = (p for p in record["plans"] if p["start_step"] < frame <= p["start_step"] + p["executed_steps"])
    check = next(c for c in record["checks"] if c["start_step"] < frame <= c["end_step"])
    return {
        "plan_start_at_R": plan["start_step"],
        "estimated_steps_at_R": plan["estimated_steps"],
        "plan_end_at_R": plan["start_step"] + plan["executed_steps"],
        "check_at_or_after_R": check["end_step"],
        "lift_confirmed_at_check": int(check["hand_lift_confirmed"]),
        "decision_at_check": check["decision"],
    }


def describe(z, labels, pads, version, task, init, success, path):
    """逐事件给出指垫与目标碗的相对位置；第 34 帧是四例新模型首次合爪前的共同观测。"""
    left, right = z["left_finger_contact"], z["right_finger_contact"]
    both = left & right
    pos = z["states"][:, :3] * 1000
    bowl = z["objects"][:, 0] * 1000
    radius = np.linalg.norm(pads[:, :, :2], axis=-1)
    close = z["actions"][:, 6] > 0
    right_at = first(right)
    row = dict(task=task, init=init, version=version, full_success=success,
               first_close=first(close)+1, first_left=first(left), first_right=right_at, first_both=first(both),
               first_hold=first(labels == 1), left_frames=int(left.sum()), right_frames=int(right.sum()),
               right_pad_frames=int(z["right_pad_contact"].sum()), left_pad_frames=int(z["left_pad_contact"].sum()))
    for t in (0, 8, 16, 24, 32, 34):
        for index, axis in enumerate("xyz"):
            row[f"hand_{axis}_mm_{t}"] = float(pos[t, index])
            row[f"bowl_minus_hand_{axis}_mm_{t}"] = float(bowl[t, index] - pos[t, index])
    if right_at is not None:
        last = int(np.flatnonzero(right)[-1])
        for index, side in enumerate(("left", "right")):
            row[f"{side}_radius_at_R_mm"] = float(radius[index, right_at])
            row[f"{side}_z_at_R_mm"] = float(pads[index, right_at, 2])
        # 指垫中心的前后差解释哪一指更靠近碗，高低差说明哪一指更先下探。
        row["right_ahead_of_left_y_at_R_mm"] = float(pads[1, right_at, 1] - pads[0, right_at, 1])
        row["left_above_right_at_R_mm"] = float(pads[0, right_at, 2] - pads[1, right_at, 2])
        row.update(contact_plan(path, right_at))
        row["last_right"] = last
        row["min_left_radius_during_R_mm"] = float(radius[0, right].min())
        row["min_left_height_during_R_mm"] = float(pads[0, right, 2].min())
        row["bowl_xy_change_until_last_R_mm"] = float(np.linalg.norm(bowl[last, :2]-bowl[34, :2]))
    return row


def load_all():
    """同起点对齐所有记录。先按接触记录确定四个单侧回合，再读取完整的两个历史开发组。"""
    with (OLD / "episodes.csv").open(encoding="utf-8-sig") as fh:
        success = {(int(x["task"]), int(x["init"]), 9000): int(x["full_task_success"])
                   for x in csv.DictReader(fh) if x["checkpoint"] == "9000"}
    with (REPORT.parent / "evaluation-results.csv").open(encoding="utf-8-sig") as fh:
        success.update({(int(x["task"]), int(x["init"]), 30000): int(x["full_task_success"])
                        for x in csv.DictReader(fh) if x["candidate"] == "update-30000"})
    offsets, half_size = pad_geometry()
    rows, records, residuals = [], {}, []
    for (task, init, version), result in sorted(success.items()):
        z, labels, path = read_pair_member(task, init, version)
        if version == 30000:
            prev = records[task, init, 9000][0]
            for field in ("states", "objects"):
                np.testing.assert_array_equal(z[field][0], prev[field][0])
        pads, errors = geometry(z, offsets, half_size)
        residuals.extend(errors)
        rows.append(describe(z, labels, pads, version, task, init, result, path))
        records[task, init, version] = z, labels, pads, path
    selected = [(r["task"], r["init"]) for r in rows
                if r["version"] == 30000 and r["left_frames"] == 0 and r["right_frames"] > 0]
    assert tuple(selected) == PAIRS and len(rows) == 20
    checks = {"paired_layouts": len(records)//2, "initial_states_exact": True, "episode_contact_flags_exact": True,
              "pairs": selected, "old_pad_contact_points": len(residuals),
              "max_axis_outside_pad_box_mm": float(max(residuals)), "pad_offsets_m": offsets.tolist(),
              "pad_half_extents_m": half_size.tolist(), "new_simulation_episodes": 0}
    return rows, records, checks


def save_evidence(rows, checks):
    """保存逐局接触与位置数据，保留没有发生的事件为空值。"""
    REPORT.mkdir(exist_ok=True, parents=True)
    with (REPORT/"grasp-comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)),
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (REPORT/"geometry-checks.json").write_text(json.dumps(checks, indent=2) + "\n")


def frame_payload(key, records, rows):
    """按已有事件导出两路未标画的 RGB 观测，接触与时间文字在网页中单独显示。"""
    import base64
    from PIL import Image

    task, init, version = key
    z, labels, pads, path = records[key]
    row = next(r for r in rows if (r["task"], r["init"], r["version"]) == key)
    with np.load(path, allow_pickle=False) as trace:
        fixed = trace["images"]
        if version == 30000:
            wrist = trace["wrist_images"]
        else:
            with np.load(WRIST / path.name, allow_pickle=False) as cam:
                for name in ("states", "objects", "actions", "success"):
                    np.testing.assert_array_equal(cam[name], trace[name])
                wrist = cam["images"]
    assert len(fixed) == len(wrist) == len(labels)
    # 显示统一时刻与各自的关键事件。没有发生的事件直接标明缺失。
    events = [34, row["first_close"]-1, row["first_right"], row["first_both"], row["first_hold"]]
    frames = {}
    for index in dict.fromkeys(events):
        if index is None:
            continue
        images = []
        for array in (fixed[index], wrist[index]):
            encoded = io.BytesIO()
            Image.fromarray(array).save(encoded, format="PNG")
            images.append(base64.b64encode(encoded.getvalue()).decode("ascii"))
        frames[index] = {"images": images, "left": bool(z["left_finger_contact"][index]),
                         "right": bool(z["right_finger_contact"][index]),
                         "height": round(float(pads[0, index, 2]), 1),
                         "radius": round(float(np.linalg.norm(pads[0, index, :2])), 1)}
    return {"summary": row, "events": events, "frames": frames}


def export_review(destination, records, rows):
    """把四个失败现场和任务 38 的旧成功参照放进一份本机可打开的网页，不上传录像。"""
    cases = [(*pair, version) for pair in PAIRS for version in (9000, 30000)]
    cases += [(38, init, 9000) for init in (11, 13, 16, 17)]
    payload = [frame_payload(key, records, rows) for key in cases]
    template = Path(__file__).with_name("right_finger_review.html").read_text()
    assert template.count("__EVIDENCE__") == 1
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(template.replace("__EVIDENCE__", json.dumps(payload, separators=(",", ":"))))


def draw_comparison(rows):
    """分别画出右指初触时左指的平距和高度。任务 38 的成功参照逐一起点标明。"""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import font_manager, pyplot as plt

    for path in (Path("/mnt/c/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")):
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    lookup = {(row["task"], row["init"], row["version"]): row for row in rows}
    ink, red, green, grey = "#183644", "#BB4C22", "#007267", "#647687"
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.3, 4.7))
    fig.subplots_adjust(top=.73, bottom=.2, wspace=.43, left=.09, right=.945)
    fig.text(.032, .91, "右指第一次碰到目标碗时，左指在哪里？", color=ink, fontsize=17, weight="bold")
    fig.text(.033, .83, "按两份模型各自的第一次右指接触对齐，比较左指垫中心相对碗参考点的位置。单位均为毫米。", color=grey, fontsize=10)
    for panel, title, axismax in [(ax, "任务 34    左指与碗的水平距离", 170), (bx, "任务 38    左指比碗参考点高多少", 80)]:
        panel.set_title(title, loc="left", color=ink, fontsize=12, pad=12)
        panel.set_xlim(0,axismax)
        panel.grid(axis="x",color="#E1E7EA",zorder=0)
        panel.tick_params(length=0, pad=6, colors=ink)
        for spine in panel.spines.values():
            spine.set_visible(False)
    ax.set_ylim(-.55, 2.5)
    ax.set_yticks([2, 1, 0], ["起点 10","起点 14","起点 17"])
    ax.set_xticks([0,40,80,120,160])
    for y, init in zip((2,1,0), (10,14,17)):
        x1,x2 = [lookup[34,init,version]["left_radius_at_R_mm"] for version in (9000,30000)]
        ax.plot([x1,x2],[y,y],color="#CFD9DD",linewidth=3,zorder=1)
        for x,color,direction,marker in [(x1,green,-1,"o"),(x2,red,1,"D")]:
            ax.scatter(x,y,s=66,c=color,zorder=2,marker=marker)
            ax.annotate(f"{x:.1f}",(x,y),xytext=(9*direction,0),textcoords="offset points",
                        ha="right" if direction<0 else "left",va="center",fontsize=11,color=color,weight="bold")
    bx.set_ylim(-.6,5.6)
    items = [(19,30000),(19,9000),(11,9000),(13,9000),(16,9000),(17,9000)]
    bx.set_yticks(range(5,-1,-1),[f"{'新' if ver==30000 else '旧'} · 起点 {i}" for i,ver in items])
    bx.set_xticks([0,20,40,60,80])
    for y, (init, version) in zip(range(5,-1,-1),items):
        x = lookup[38,init,version]["left_z_at_R_mm"]
        color = red if version == 30000 else grey if init == 19 else green
        bx.barh(y,x,color=color,height=.5,zorder=2)
        bx.text(x+1.7,y,f"{x:.1f}",fontsize=10,color=color,weight="bold",va="center")
    fig.text(.033,.062,"● 旧 9,000 次完成",color=green,fontsize=10)
    fig.text(.23,.062,"◆ 新 30,000 次失败",color=red,fontsize=10)
    fig.text(.43,.062,"■ 旧 9,000 次也失败",color=grey,fontsize=10)
    fig.text(.63,.062,"任务 38 的四次旧成功来自其他起点。",color=ink,fontsize=10)
    fig.savefig(REPORT/"grasp-comparison.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    """只读执行取证，输出对照数据、检查证据和可选的 Windows 画面对照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, help="只在指定的本地位置导出含原始观测的逐帧对照页")
    args = parser.parse_args()
    rows, records, checks = load_all()
    save_evidence(rows, checks)
    draw_comparison(rows)
    if args.review:
        export_review(args.review, records, rows)
    print(json.dumps(checks, ensure_ascii=False))


if __name__ == "__main__":
    main()
