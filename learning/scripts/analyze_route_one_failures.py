"""只读既有路线一放盘对照，分析 7500 与 11500 次权重的失败过程。

输入是已经保存的 CSV、JSON 和 NumPy 轨迹，不启动仿真、模型采样或训练。
针对本轮固定放盘案例输出逐计划与回合统计、中文报告、曲线及现场画面。
主产物保存到 Windows，
供学习网站展示的小图与数据副本保存到 learning/reports。
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
GOALS = ROOT / "wm-robot-lab/outputs/route-one/placement-goal-source-validated"
LOOP = Path("/mnt/e/Research/Job/videos/2026-11-25_placement_closed_loop/data")
DURATION = Path("/mnt/e/Research/Job/videos/2026-11-25_placement_duration/data")
ARTIFACTS = Path("/mnt/e/Research/Job/videos/2026-11-25_placement_diagnosis")
REPORT = ROOT / "learning/reports/route-one-placement-diagnosis.md"
METRICS = ROOT / "wm-robot-lab/outputs/monitor/route-one/supervised-seed7/metrics.jsonl"
FONT = Path("/mnt/c/Windows/Fonts/msyh.ttc")


def read_csv(path):
    """读取已有 CSV，兼容 Windows 输出中的 UTF-8 字节序标记。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_trace(folder, stem):
    """加载一条已保存轨迹和对应计划日志，不改变原始产物。"""
    with np.load(folder / f"{stem}.npz", allow_pickle=False) as source:
        arrays = {name: source[name] for name in source.files}
    log = folder / f"{stem}.json"
    return arrays, json.loads(log.read_text()) if log.exists() else None


def distance_series(arrays):
    """由离线真实坐标计算碗盘水平中心距和高度差，单位为厘米。"""
    keys = arrays["obj_keys"].tolist()
    bowl = arrays["objects"][:, keys.index("akita_black_bowl_1_pos")]
    plate = arrays["objects"][:, keys.index("plate_1_pos")]
    return np.linalg.norm((bowl - plate)[:, :2], axis=1) * 100, (bowl[:, 2] - plate[:, 2]) * 100


def trajectory_summary(task, episode, checkpoint, arrays, log):
    """汇总既有成功、夹爪、位移和计划数量，明确动作前后的帧号。"""
    distance, height = distance_series(arrays)
    actions = arrays["actions"]
    attained = np.flatnonzero(arrays["success"])
    opened = np.flatnonzero(actions[:, 6] < 0)
    first = int(opened[0]) if opened.size else None
    result = {
        "task": task, "episode": episode, "checkpoint": checkpoint,
        "executed_steps": len(actions), "environment_success": bool(attained.size),
        "first_success_step": int(attained[0]) if attained.size else None,
        "first_open_action_one_based": first + 1 if first is not None else None,
        "first_open_pre_observation": first,
        "xy_before_first_open_cm": float(distance[first]) if first is not None else None,
        "xy_after_first_open_cm": float(distance[first + 1]) if first is not None else None,
        "xy_initial_cm": float(distance[0]), "xy_min_cm": float(distance.min()),
        "xy_min_frame": int(distance.argmin()), "xy_final_cm": float(distance[-1]),
        "height_final_cm": float(height[-1]), "last_gripper_command": float(actions[-1, 6]),
        "final_finger_width_m": float(arrays["states"][-1, 6] - arrays["states"][-1, 7]),
        "plans": len(log["plans"]), "short_plans": sum(p["planned_steps"] in (1, 2) for p in log["plans"]),
        "camera_replans": sum(c["decision"] == "camera_bowl_not_following" for c in log["checks"]),
        "stop_reason": log["stop_reason"],
    }
    return result


def plan_details(task, episode, checkpoint, arrays, log):
    """将每次计划与真实执行起止位置配对，保留长度及判断置信度。"""
    distance, height = distance_series(arrays)
    rows = []
    for number, plan in enumerate(log["plans"], 1):
        start = plan["start_step"]
        end = start + plan["executed_steps"]
        rows.append({
            "task": task, "episode": episode, "checkpoint": checkpoint, "plan": number,
            "start_step": start, "end_step": end, "reason": plan["reason"],
            "estimated_steps": plan["estimated_steps"], "planned_steps": plan["planned_steps"],
            "executed_steps": plan["executed_steps"], "mode_probability": plan["mode_probability"],
            "xy_start_cm": float(distance[start]), "xy_end_cm": float(distance[end]),
            "height_start_cm": float(height[start]), "height_end_cm": float(height[end]),
        })
    return rows


def compare_saved_conditions():
    """核对既有目标与步数对照的起点、目标及噪声是否一致，防止把不同条件当成配对。"""
    baseline, _ = load_trace(GOALS, "task34-ep1300-11500-predicted_goal")
    shorter, _ = load_trace(DURATION, "task34-ep1300-11500-estimated_steps")
    truth, _ = load_trace(GOALS, "task38-ep1287-11500-demonstrated_goal")
    predicted, _ = load_trace(GOALS, "task38-ep1287-11500-predicted_goal")
    checks = {
        "1300_same_goal": np.array_equal(baseline["goal_features_used"], shorter["goal_features_used"]),
        "1300_same_start_state": np.array_equal(baseline["states"][0], shorter["states"][0]),
        "1300_same_start_objects": np.array_equal(baseline["objects"][0], shorter["objects"][0]),
        "1287_same_start_state": np.array_equal(truth["states"][0], predicted["states"][0]),
        "1287_same_start_objects": np.array_equal(truth["objects"][0], predicted["objects"][0]),
    }
    for name in ("initial_visual_noise", "initial_action_noise"):
        checks["1300_same_noise_prefix_" + name] = np.array_equal(baseline[name][:len(shorter[name])], shorter[name])
        checks["1287_same_noise_" + name] = np.array_equal(truth[name], predicted[name])
    if not all(checks.values()):
        raise ValueError("既有对照的配对条件不一致，停止生成因果解释。")
    return checks


def training_metrics():
    """读取两份权重当时的训练和验证指标，不重新评估或改动选模规则。"""
    result = {}
    for line in METRICS.read_text().splitlines():
        record = json.loads(line)
        if record["step"] in (7500, 11500):
            result[str(record["step"])] = record["metrics"]
    if set(result) != {"7500", "11500"}:
        raise ValueError("缺少需要比较的训练指标。")
    return result


def audit_supervision():
    """核对首训标签摘要，统计完整示教中哪些合爪后张开动作实际进入监督。"""
    import hashlib
    import torch
    labels = ROOT / "wm-robot-lab/outputs/route-one/supervised-seed7/subgoals.csv"
    checkpoint = ROOT / "wm-robot-lab/outputs/route-one/supervised-seed7/best.pt"
    snapshot = torch.load(checkpoint, map_location="cpu", weights_only=False)["snapshot"]
    digest = hashlib.sha256(labels.read_bytes()).hexdigest()
    if snapshot["labels_sha256"] != digest:
        raise ValueError("当前标签与实际首训权重记录的标签摘要不同。")
    by_replay = {}
    for row in read_csv(labels):
        key = row["split"], int(row["task"]), int(row["episode"])
        by_replay.setdefault(key, []).append(row)
    rows = []
    for (split, task, episode), labels_for_episode in sorted(by_replay.items()):
        goal = max(int(row["goal_frame"]) for row in labels_for_episode)
        starts = {int(row["start_frame"]) for row in labels_for_episode}
        if starts != set(range(goal)):
            raise ValueError("监督起点不是预期的连续前缀，不能用终点推导动作覆盖。")
        source = ROOT / f"wm-robot-lab/outputs/d4-branches/{task}/ep{episode:04d}/replay.npz"
        with np.load(source, allow_pickle=False) as trace:
            actions = trace["actions"]
        closed = np.flatnonzero(actions[:, 6] > 0)
        first_close = int(closed[0]) if closed.size else len(actions)
        released = np.flatnonzero((actions[:, 6] < 0) & (np.arange(len(actions)) > first_close))
        rows.append({
            "split": split, "task": task, "episode": episode,
            "last_labelled_goal_frame": goal, "supervised_windows": len(labels_for_episode),
            "recorded_control_steps": len(actions), "excluded_tail_steps": len(actions) - goal,
            "last_supervised_gripper_command": float(actions[goal - 1, 6]),
            "first_open_after_close_one_based": int(released[0] + 1) if released.size else None,
            "has_recorded_open_after_close": bool(released.size),
            "all_open_after_close_excluded": bool(released.size and released[0] >= goal),
            "recorded_open_after_close_steps": int(released.size),
            "supervised_open_after_close_steps": int((released < goal).sum()),
        })
    summary = {"labels_sha256": digest, "checkpoint_labels_verified": True, "splits": {}}
    for split in ("train", "val"):
        part = [row for row in rows if row["split"] == split]
        summary["splits"][split] = {
            "episodes": len(part), "supervised_windows": sum(row["supervised_windows"] for row in part),
            "with_recorded_open_after_close": sum(row["has_recorded_open_after_close"] for row in part),
            "all_open_after_close_excluded": sum(row["all_open_after_close_excluded"] for row in part),
            "last_supervised_command_closed": sum(row["last_supervised_gripper_command"] > 0 for row in part),
            "excluded_tail_steps": sum(row["excluded_tail_steps"] for row in part),
            "recorded_open_after_close_steps": sum(row["recorded_open_after_close_steps"] for row in part),
            "supervised_open_after_close_steps": sum(row["supervised_open_after_close_steps"] for row in part),
        }
    return summary, rows


def write_csv(path, rows):
    """按统一字段顺序保存分析表，便于人工筛选每次计划。"""
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_traces(traces, output):
    """绘制首块与首次松爪附近的距离、高度和夹爪命令，完整数据仍保存在 CSV。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(FONT))
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    figure, axes = plt.subplots(3, 2, figsize=(13, 9), sharex="col", constrained_layout=True)
    for column, (task, episode) in enumerate(((34, 1300), (38, 1287))):
        later, later_log = traces[task, episode, 11500]
        opened = np.flatnonzero(later["actions"][:, 6] < 0)
        first_open = int(opened[0]) + 1 if opened.size else 0
        limit = max(later_log["plans"][0]["planned_steps"], first_open) + 8
        for checkpoint, color in ((7500, "#405cdb"), (11500, "#bd684b")):
            arrays, _ = traces[task, episode, checkpoint]
            distance, height = distance_series(arrays)
            step = np.arange(len(distance))
            axes[0, column].plot(step, distance, color=color, label=f"{checkpoint} 次权重")
            axes[1, column].plot(step, height, color=color)
            axes[2, column].step(np.arange(len(arrays["actions"])), arrays["actions"][:, 6], where="post", color=color)
            attained = np.flatnonzero(arrays["success"])
            if attained.size:
                at = int(attained[0])
                axes[0, column].scatter([at], [distance[at]], color=color, s=35, zorder=5)
                axes[0, column].annotate(f"第 {at} 步环境达标\n此时仍是合爪命令", (at, distance[at]), xytext=(5, 12), textcoords="offset points", fontsize=8)
        axes[0, column].axhline(3, color="#8c929e", linestyle="--", linewidth=1, label="环境原有水平距离范围 3 cm")
        axes[1, column].axhline(0, color="#8c929e", linestyle="--", linewidth=1)
        axes[0, column].set_title(f"任务 {task}，示教 {episode}：放大前 {limit} 个控制步")
        axes[0, column].legend(fontsize=8)
        axes[2, column].set_yticks([-1, 1], ["张开命令", "闭合命令"])
        axes[2, column].set_xlabel("从示教恢复起点起累计的控制步")
        for row in range(3):
            axes[row, column].set_xlim(0, limit)
            axes[row, column].grid(alpha=.2)
        axes[0, column].set_ylabel("碗与盘子水平中心距 / cm")
        axes[1, column].set_ylabel("碗中心相对盘中心高度 / cm")
        axes[2, column].set_ylabel("实际发出的夹爪命令")
    figure.suptitle("既有轨迹复查：靠近过盘子，并不保证下放后仍对准")
    figure.savefig(output / "distance-and-gripper.png", dpi=160)
    plt.close(figure)


def contact_sheet(traces, task, episode, output):
    """导出真实相机画面对照；提前结束一侧明确标注末帧，不伪造后续观测。"""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(FONT), 18)
    title_font = ImageFont.truetype(str(FONT), 23)
    later, _ = traces[task, episode, 11500]
    opened = np.flatnonzero(later["actions"][:, 6] < 0)
    first_open = int(opened[0]) + 1 if opened.size else 0
    frames = sorted(set([0, 8, 16, first_open, len(later["actions"])]))
    width = 280 * len(frames)
    image = Image.new("RGB", (width, 750), "#f2f1ed")
    draw = ImageDraw.Draw(image)
    draw.text((15, 12), f"示教 {episode} 的真实相机观测；上排 7500，下排 11500", font=title_font, fill="#202739")
    for row, checkpoint in enumerate((7500, 11500)):
        arrays, _ = traces[task, episode, checkpoint]
        count = len(arrays["actions"])
        distance, _ = distance_series(arrays)
        for col, step in enumerate(frames):
            actual = min(step, count)
            x, y = col * 280 + 12, 60 + row * 340
            image.paste(Image.fromarray(arrays["images"][actual]), (x, y))
            caption = f"第 {step} 步" if step <= count else f"第 {count} 步已结束\n沿用末帧供对照"
            draw.text((x, y + 258), caption, font=font, fill="#202739")
            draw.text((x, y + 308), f"水平中心距 {distance[actual]:.2f} cm", font=font, fill="#202739")
    image.save(output / f"episode-{episode}-frames.png")


def write_report(output, summary, metrics):
    """写旧权重调查报告，并复制已有修复说明和小型证据供 Windows 阅读。"""
    lines = [
        "# 路线一 7500 与 11500 次权重的放盘失败调查", "",
        "本轮只读取已保存的示教目标对照、步数对照、连续反馈轨迹与训练日志，没有启动新的仿真、模型采样或训练。物体真值只用于离线复查，没有作为新的控制输入。", "",
        "## 已查清的两种失败", "",
        "| 起点 | 7500 次权重 | 11500 次权重 | 现有对照给出的定位 |",
        "| --- | --- | --- | --- |",
        "| 任务 34，示教 1300 | 第 16 步触发环境条件。 | 下放时向外偏，第 16 个动作开始张开；发出前水平中心距 3.61 cm，超过环境已有的 3 cm 范围。第 19 步结束首块时为 3.88 cm，后续执行至 300 步仍未恢复。 | 相同自产目标下，长度 27 的生成在第 18 步就触发条件；长度 19 的生成失败。目标和前缀噪声已核对一致。 |",
        "| 任务 38，示教 1287 | 第 28 步触发环境条件。 | 第 16 步曾靠近至 1.30 cm；下放过程中又偏到首块末尾的 3.08 cm，随后越走越远，300 步结束时为 10.93 cm。 | 同一起点、长度 32 和相同噪声，真实目标条件能触发成功，自产目标条件失败。 |", "",
        "1300 不是简单地“19 步比 27 步少，所以没来得及做完”：27 步条件生成的动作在第 18 步已经达标，早于 19 步上限。块长既影响执行长度，也作为生成条件改变整段轨迹。现有证据支持长度条件与动作生成之间的配合存在问题，不能把原因只归为计数不准。", "",
        "1287 的目标特征平均误差在 11500 次权重时为 0.1582，7500 次为 0.1701，较小的全图平均误差并没有对应更好的该例动作结果。真实目标与自产目标的配对结果证明动作生成对目标条件敏感，但尚未证明是哪一个空间格子或物体信息导致了偏差。", "",
        "## 已确认的动作监督缺口", "",
        "原始文件保存完整示教，但当前目标标签把终点放在最后一段连续环境成功的第一帧 G。标签起点只覆盖 0 到 G−1，每段有效动作也只到对应目标为止，因此 G 以后的动作不参与这一轮监督。已核对标签 SHA-256 与 7500 次权重保存的训练快照一致。", "",
        "| 原始动作覆盖（按时间步去重） | 训练分区 | 验证分区 |", "| --- | ---: | ---: |",
        f"| 完整示教数 | {summary['supervision']['splits']['train']['episodes']} | {summary['supervision']['splits']['val']['episodes']} |",
        f"| 原始记录中存在合爪后张开命令的示教 | {summary['supervision']['splits']['train']['with_recorded_open_after_close']} | {summary['supervision']['splits']['val']['with_recorded_open_after_close']} |",
        f"| 合爪后张开命令被全部截掉的示教 | {summary['supervision']['splits']['train']['all_open_after_close_excluded']} | {summary['supervision']['splits']['val']['all_open_after_close_excluded']} |",
        f"| 最后一个监督动作仍为合爪的示教 | {summary['supervision']['splits']['train']['last_supervised_command_closed']} | {summary['supervision']['splits']['val']['last_supervised_command_closed']} |",
        f"| 原始记录的合爪后张开动作步数 | {summary['supervision']['splits']['train']['recorded_open_after_close_steps']} | {summary['supervision']['splits']['val']['recorded_open_after_close_steps']} |",
        f"| 实际被标签覆盖的合爪后张开动作步数 | {summary['supervision']['splits']['train']['supervised_open_after_close_steps']} | {summary['supervision']['splits']['val']['supervised_open_after_close_steps']} |", "",
        "至少 22/43 条训练示教的合爪后张开动作完全没有进入监督。这里的张开指第一次合爪之后出现的负夹爪命令，可能包含重试，不把每个张开都自动认定为最终松爪。步数按原始轨迹中的唯一控制步计数，不是重叠窗口抽样频率或损失权重。", "",
        "这明确说明完整放盘目标的监督覆盖有缺口；也说明“使用完整示教文件”不等于“完整示教的每个动作都被训练了”。该缺口两份权重共有，不能单独解释 11500 次相对 7500 次的退步；后期退步还需结合动作验证误差与目标、长度条件对照解释。未擅自改标签或开始重训。", "",
        "修复讨论应优先确认是否把松爪、撤手和保持稳定纳入训练终点，再补回相应动作监督。不能只让验收多跑几帧，而训练仍在更早的目标处截断。", "",
        "## 每八步检查目前做到了什么", "",
        "现有控制器会更新真实观测，但只有“合爪后手向上抬、相机认为碗没有跟上”会在长块中途触发重算。放盘时手向下移动，这个判据不适用；没有另外实现横向放偏的触发条件。因此每八步看一次，不等于每八步必定重新生成，也不等于能识别所有偏离。两个失败回合的后续重算全部由块结束触发，相机偏离触发次数为零。", "",
        "## 成功数字的准确含义", "",
        f"7500 次权重有 9/9 回合、11500 次有 7/9 回合触发现有环境条件。共 {summary['successful_with_closed_last_command']} 个达标回合，最后一个实际发出的命令全部是合爪。两组测试均在首次环境成功时立即结束。", "",
        "环境条件主要检查碗盘接触及位置，本身不单独要求夹爪张开、手撤离和长期稳定。上述结果只能作为环境判据下的成功，不能声称模型已经验证完成“松爪后稳稳放好”。手指位置也保存在 episodes.csv 中，可供复查。", "",
        "## 训练后期发生了什么", "",
        "| 指标 | 7500 次 | 11500 次 |", "| --- | ---: | ---: |",
    ]
    for name, label in [
        ("train/actions", "训练动作流损失"), ("val/actions", "验证动作流损失"),
        ("val/visual", "验证视觉流损失"), ("val/goal", "验证目标特征损失"),
        ("val/joint_selection", "现有联合选模分数"),
    ]:
        lines.append(f"| {label} | {metrics['7500'][name]:.4f} | {metrics['11500'][name]:.4f} |")
    lines += [
        "", "动作在训练集上拟合更好、在验证集上更差，过拟合迹象仍在。视觉改善和目标平均误差略降，并未保证动作更可靠。它们是已有训练趋势，不能据此证明每一次具体失败都由过拟合单独造成。", "",
        "## 本轮统计公式与口径", "",
        "- 水平中心距：d[t] = 100 × ||bowl_xy[t] − plate_xy[t]||₂，单位厘米；高度差为 100 × (bowl_z[t] − plate_z[t])。",
        "- 实际动作 a[t] 在状态 s[t] 之后执行，对应新观测 s[t+1]。首次张开动作的编号为 min{t: a[t,6] < 0} + 1；张开前距离取 s[t]。",
        "- 目标误差为全部 16×128 个标准化 PCA 特征的平方差均值，不是厘米误差。",
        "- 动作流损失先在七个动作维上取均方误差，再按有效控制步平均；目标速度为真实标准化动作减初始高斯噪声。验证表读取训练当时记录，没有重算分数。",
        "- 现有联合选模分数 = (验证视觉流损失 + 验证动作流损失) / 2。分开保存动作较好权重的建议尚未实现。",
        "- 相机偏离次数按现有日志中的 camera_bowl_not_following 计数，没有新增偏离阈值或成功定义。",
        "- 动作监督区间：每条标签覆盖 [起点, 起点 + min(目标帧−起点, 32))；本轮每条示教的起点覆盖 0 到 G−1，所有监督动作的合集为 [0,G)，G 以后的原始动作被排除。", "",
        "## 可供用户决定的改进方向", "",
        "1. 先明确验收是否要求松爪并撤手后仍稳定，再让目标帧、剩余步数标签和回合结束条件采用相同的完成含义。此处没有擅自增加稳定时间或改变成功阈值。",
        "2. 保留 7500 次权重作对照；下次训练分别保存动作验证较好与联合评分较好的权重。当前对照不能证明它在所有任务上全面更好。",
        "3. 对 1287 一类目标条件敏感的例子，优先讨论如何缩小“训练读取真实目标、部署读取自产目标”的差别，具体训练配方由用户决定。",
        "4. 对 1300 一类长度改变后轨迹就放偏的例子，针对生成长度与下放、松爪动作的配合设计后续对照；延长空转或单独追求步数标签命中率都不足以证明已经修好。",
        "5. 反馈控制可讨论两种方向：每八步都重算，或增加相机可用的放盘偏离判断后再重算。前者会更频繁改计划和增加生成计算，后者需要明确识别方法和触发条件。当前尚未实现或测试这两种改法。",
        "6. 后续数据优先补正确的放偏修正、重新抓取和稳定放盘过程；有意扰动动作仍不直接作为模仿标签。", "",
        "## 证据文件与现场图", "",
        "完整每次规划和真实位置变化保存在同目录数据中。Windows 主产物目录为 E:/Research/Job/videos/2026-11-25_placement_diagnosis。", "",
        "![首块附近的距离、高度与夹爪命令](route-one-placement-diagnosis/distance-and-gripper.png)", "",
        "![示教1300现场对照](route-one-placement-diagnosis/episode-1300-frames.png)", "",
        "![示教1287现场对照](route-one-placement-diagnosis/episode-1287-frames.png)", "",
        "[监督覆盖明细](route-one-placement-diagnosis/supervision-coverage.csv) · [逐回合统计](route-one-placement-diagnosis/episodes.csv) · [逐计划统计](route-one-placement-diagnosis/plans.csv) · [配对核对与指标](route-one-placement-diagnosis/summary.json)", "",
    ]
    repair_report = ROOT / "learning/reports/route-one-complete-demo-supervision.md"
    if repair_report.exists():
        lines[2:2] = ["**修复进度**：用户已确认完整示教，监督尾段已补齐；两份旧模型还没有用新标签训练。见[完整示教修复](route-one-complete-demo-supervision.md)。", ""]
    release_report = ROOT / "learning/reports/route-one-release-subgoals.md"
    if release_report.exists():
        lines[2:2] = ["**最新状态**：松爪与安全撤离关键点已按用户确认规则实现，尚未开始训练。见[关键点实现与预览](route-one-release-subgoals.md)。", ""]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    windows_text = "\n".join(lines).replace("](route-one-placement-diagnosis/", "](")
    (output / "report.md").write_text(windows_text, encoding="utf-8")
    (output / REPORT.name).write_text(windows_text, encoding="utf-8")
    # 为 Windows 报告复制相关修复说明和小型证据文件，保持相对链接可读。
    for related in (repair_report, release_report):
        if not related.exists():
            continue
        related_text = related.read_text(encoding="utf-8")
        for folder in ("src", "scripts", "configs", "data"):
            related_text = related_text.replace(
                f"](../{folder}/", f"](http://127.0.0.1:8767/source/learning/{folder}/",
            )
        destination = output / related.name
        if destination.resolve() != related.resolve():
            destination.write_text(related_text, encoding="utf-8")
        source_folder = related.with_suffix("")
        if source_folder.is_dir():
            target_folder = output / source_folder.name
            if target_folder.resolve() == source_folder.resolve():
                continue
            target_folder.mkdir(parents=True, exist_ok=True)
            for source in source_folder.iterdir():
                if source.is_file():
                    shutil.copy2(source, target_folder / source.name)


def main():
    """执行只读调查并保存可复查证据，不修改权重或控制逻辑。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loop", type=Path, default=LOOP)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    args.artifacts.mkdir(parents=True, exist_ok=True)
    traces, summaries, plans = {}, [], []
    for row in read_csv(args.loop / "episodes.csv"):
        task, episode, checkpoint = (int(row[name]) for name in ("task", "episode", "checkpoint"))
        arrays, log = load_trace(args.loop, f"task{task}-ep{episode}-{checkpoint}")
        summaries.append(trajectory_summary(task, episode, checkpoint, arrays, log))
        if episode in (1300, 1287):
            traces[task, episode, checkpoint] = arrays, log
            plans.extend(plan_details(task, episode, checkpoint, arrays, log))
    pairs = compare_saved_conditions()
    metrics = training_metrics()
    supervision, coverage_rows = audit_supervision()
    summary = {
        "supervision": supervision,
        "successful_with_closed_last_command": sum(x["environment_success"] and x["last_gripper_command"] > 0 for x in summaries),
        "successful_episodes": sum(x["environment_success"] for x in summaries),
        "paired_checks": pairs, "training_metrics": metrics,
        "source_loop": str(args.loop), "new_simulation_or_training": False,
    }
    write_csv(args.artifacts / "supervision-coverage.csv", coverage_rows)
    write_csv(args.artifacts / "episodes.csv", summaries)
    write_csv(args.artifacts / "plans.csv", plans)
    (args.artifacts / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_traces(traces, args.artifacts)
    for task, episode in ((34, 1300), (38, 1287)):
        contact_sheet(traces, task, episode, args.artifacts)
    write_report(args.artifacts, summary, metrics)
    target = REPORT.with_suffix("")
    target.mkdir(parents=True, exist_ok=True)
    for path in args.artifacts.iterdir():
        if path.suffix in {".png", ".csv", ".json"}:
            shutil.copy2(path, target / path.name)
    print(json.dumps({"episodes": len(summaries), "analyzed_plans": len(plans), "paired_checks": all(pairs.values()), "successes_with_closed_last_command": summary["successful_with_closed_last_command"], "report": str(REPORT), "artifacts": str(args.artifacts)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
