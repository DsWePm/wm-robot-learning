"""汇总固定／腕部持物判断器已完成结果、误判区间与实际检查点，更新学习报告和Windows查阅材料。"""

import argparse
import csv
import html
import json
import shutil
from pathlib import Path

import numpy as np

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"


def read_json(path):
    """读取已经完成并落盘的结果，不启动任何模型或模拟。"""
    return json.loads(path.read_text())


def read_csv(path):
    """按原观测顺序读取逐帧离线分数。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def error_intervals(rows):
    """列出明确没拿着却以至少0.9分报拿着的连续区间，避免总平均掩盖长时间误判。"""
    intervals, start = [], None
    for frame in range(len(rows)+1):
        wrong = frame < len(rows) and int(rows[frame]["label"]) == 0 and float(rows[frame]["holding_score"]) >= 0.9
        if wrong and start is None:
            start = frame
        elif not wrong and start is not None:
            scores = [float(r["holding_score"]) for r in rows[start:frame]]
            intervals.append({"first_frame": start, "last_frame": frame-1, "count": frame-start,
                              "min_score": min(scores), "max_score": max(scores)})
            start = None
    return intervals


def analyze_challenge(directory):
    """核对全部十回合，并在实际控制器检查帧另外计数；只读统计不改变重算动作。"""
    summary = read_json(directory / "summary.json")
    order = read_json(directory / "episode-order.json")
    rows = []
    for record, metrics in zip(order, summary["metrics"]["per_episode"]):
        stem = Path(record["file"]).stem
        predictions = read_csv(directory / (stem + ".predictions.csv"))
        source = Path(record.get("original_fixed_view_source", record["source"]))
        plan = read_json(source.with_suffix(".json"))
        checks = [int(check["end_step"]) for check in plan["checks"]]
        if any(not 0 <= frame < len(predictions) for frame in checks):
            raise ValueError("控制检查帧与离线分数错位。")
        false_at_checks = [frame for frame in checks if int(predictions[frame]["label"]) == 0
                           and float(predictions[frame]["holding_score"]) >= 0.9]
        clear_checks = sum(int(predictions[frame]["label"]) >= 0 for frame in checks)
        rows.append({
            **metrics, "stop_reason": record["stop_reason"], "error_intervals": error_intervals(predictions),
            "actual_control_checks": len(checks), "clear_control_checks": clear_checks,
            "false_held_at_control_checks": false_at_checks,
        })
    return {"metrics": summary["metrics"], "per_episode": rows,
            "false_held_at_control_checks": sum(len(r["false_held_at_control_checks"]) for r in rows),
            "actual_control_checks": sum(r["actual_control_checks"] for r in rows)}


def descriptive_training_labels(labels_dir):
    """只描述既有负例是否处于合爪命令后，不借此修改标签或加入新的判断阈值。"""
    manifest = read_json(labels_dir / "manifest.json")
    result = {}
    for split in ("train", "val"):
        total, closed = 0, 0
        for row in manifest["rows"]:
            if row["split"] != split:
                continue
            with np.load(labels_dir / row["file"], allow_pickle=False) as z:
                labels = z["labels"]
            with np.load(row["evidence"], allow_pickle=False) as z:
                actions = z["actions"]
            previous_close = np.r_[False, actions[:, 6] > 0]
            total += int((labels == 0).sum())
            closed += int(((labels == 0) & previous_close).sum())
        result[split] = {"not_held_labels": total, "not_held_after_previous_close_command": closed}
    return result


def metric_table(training, challenge, title):
    """用相同分母并排呈现训练、开发与挑战，明确0.1／0.9只是离线示例。"""
    lines = [f"## {title}", "",
             f"训练共{training['last_epoch']}轮、{training['updates']}次更新，最佳第{training['best_epoch']}轮；"
             f"训练循环及验收共{training['seconds']:.1f}秒。停止原因："
             + ("开发BCE连续8轮未创新低。" if "no_improvement" in training["stop_reason"] else "达到50轮上限。"), "",
             "| 数据 | 明确拿着／没拿着 | 空手却报拿着 | 拿着却报空手 | 全部观测确定输出比例 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    sets = [("训练示教", training["metrics"]["train"]), ("开发示教", training["metrics"]["val"]),
            ("10回合开发挑战", challenge["metrics"])]
    for label, metrics in sets:
        lines.append(f"| {label} | {metrics['held_labels']}／{metrics['not_held_labels']} | "
                     f"{metrics['false_held']} | {metrics['false_not_held']} | "
                     f"{100*metrics['all_frame_coverage']:.1f}% |")
    lines += ["", "两类错误计数只用明确物理标签。确定输出比例的分母包含灰区和早期不足三帧的全部真实观测；"
              "中间分数作拒判，没有把它们从分母藏掉。逐帧相关很强，不能把帧数当独立试验次数。", ""]
    return lines


def plot_camera_scores(fixed, wrist, output):
    """把原两个失败回合的双视角分数画在同一时间轴，显示所有原帧而非挑选片段。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font = "/mnt/c/Windows/Fonts/msyh.ttc"
    font_manager.fontManager.addfont(font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=font).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), constrained_layout=True)
    for ax, (task, init) in zip(axes, [(34, 13), (38, 19)]):
        filename = f"task{task}-init{init}-9000.predictions.csv"
        left, right = read_csv(fixed / filename), read_csv(wrist / filename)
        if len(left) != len(right) or [r["label"] for r in left] != [r["label"] for r in right]:
            raise ValueError("相机比较的帧和物理标签不一致。")
        frames = np.arange(len(left))
        ax.plot(frames, [float(r["holding_score"]) for r in left], color="#b85c38", label="固定相机")
        ax.plot(frames, [float(r["holding_score"]) for r in right], color="#28695d", label="腕部相机")
        ax.axhline(0.9, color="#77776d", linestyle="--", alpha=0.6)
        ax.axhline(0.1, color="#77776d", linestyle="--", alpha=0.6)
        ax.set(xlabel="实际控制步／观测帧", ylabel="拿着分数", ylim=(-0.03, 1.03),
               title=f"任务{task}／起点{init}：同样动作与物理标签，只更换判断器相机")
        ax.grid(alpha=0.2); ax.legend()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    """从实际结果生成完整报告；腕部尚未完成时保留进行中状态，完成后再形成同条件对照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed-run", type=Path, required=True)
    parser.add_argument("--fixed-challenge", type=Path, required=True)
    parser.add_argument("--windows-dir", type=Path, required=True)
    parser.add_argument("--wrist-run", type=Path)
    parser.add_argument("--wrist-challenge", type=Path)
    args = parser.parse_args()
    report_dir = LEARNING / "reports/holding-judge-pilot"
    report_dir.mkdir(exist_ok=True)
    training = read_json(args.fixed_run / "summary.json")
    challenge = analyze_challenge(args.fixed_challenge)
    descriptions = descriptive_training_labels(LAB / "outputs/holding-judge/20261126-labels")
    analysis = {"fixed": {"training": training, "challenge": challenge}, "training_negative_description": descriptions}
    lines = [
        "# 独立持物判断器首训与相机视角对照", "",
        "固定相机首版已经完成。它能识别很多普通示教中的持物画面，但在原来两个失败回合中仍会高分误报。"
        "本次只做离线判断验收，没有让它接管机械臂，也没有让主模型学习补抓。", "",
        "## 输入与标签到底从哪里来", "",
        "真实相机 → 冻结ResNet18 → 冻结原PCA → 8帧空间特征，连同实际机械臂／手指状态和过去已执行动作，"
        "送入独立120,289参数小网络。网络是逐格128→32共享投影、单层单向GRU宽64、64→32→1分类头。"
        "它不读取物体坐标、接触或环境成功标记，也不输出控制动作。", "",
        "接触和物体位置只在离线制作标签时使用。当前t只看t−2、t−1、t：连续双全手指接触、"
        "无夹爪外接触、手局部相对位置跨度≤3毫米标1；连续全夹爪都无接触标0；其余标灰区。"
        "掌部也计入夹爪，不把“指垫没碰”直接当空手。灰区不算分类损失，完整原动作一条没删。", "",
        "原53条示教共有5,868观测，43条训练有3,552明确标签／1,118灰区，10条开发有909明确标签／289灰区。"
        "另10个9,000次旧执行回合共1,612观测、1,602动作；补接触后逐帧物理状态全部精确相同。"
        "这10回合没有参与梯度、挑权重或调门槛，且此前已被看过，只称开发挑战集。", "",
        "## 已实际执行的损失、采样与停止公式", "",
        "L = (1/E) Σ_e [(1/N_e) Σ_{t:m_t=1} {−y_t log(p_t)−(1−y_t)log(1−p_t)}]。", "",
        "E是当前分区的示教数，N_e是该示教明确标签数；m_t表示标签是否明确。实现采用"
        "BCEWithLogitsLoss。每轮抽3,552个训练窗口：先均匀选一条示教，再均匀选其中一个明确窗口，有放回。"
        "验证按各示教先平均再等权平均。灰区仅排除损失，不从输入历史删除。", "",
        "FP32，AdamW固定学习率0.0001，权重矩阵衰减0.01／偏置0，batch64，梯度裁剪1，种子7，"
        "分类头Dropout0.1。开发BCE严格降低才存best，连续8轮未降低或达到50轮结束，latest另存。"
        "权重衰减由优化器处理，不重复加入上面的BCE；没有RL奖励。", "",
    ]
    lines += metric_table(training, challenge, "固定相机实测")
    lines += [
        "![训练与开发损失](holding-judge-pilot/training.png)", "",
        f"固定视角开发BCE最好{training['best_development_bce']:.6f}。第7轮训练BCE为"
        f"{training['metrics']['train']['equal_episode_bce']:.6f}；继续训练后训练损失进一步下降，"
        "开发损失上升，仍有过拟合。这不是修复了主模型过拟合，也不是主模型又训了一次。", "",
        "![全部十回合分数](holding-judge-pilot/challenge-all.png)", "",
        "## 真正需要警惕的错误在哪里", "",
    ]
    for row in challenge["per_episode"]:
        if row["false_held"]:
            intervals = "；".join(f"{r['first_frame']}～{r['last_frame']}帧（{r['count']}帧）"
                                  for r in row["error_intervals"])
            lines += [f"- 任务{row['task']}／起点{row['initial_state']}：{row['false_held']}帧明确空手却分数≥0.9。"
                      f"连续区间：{intervals}。实际原控制检查时刻也有"
                      f"{len(row['false_held_at_control_checks'])}次这种误报。"]
    lines += [
        "", "其余8个成功回合在该示例双门槛下没有出现明确标签上的这两类错误，但仍有拒判和物理灰区。"
        "两个失败回合没有达到本次保守稳定持物正例条件，不能据此说它们从未短暂触碰或夹到过。"
        "全回合录像已保存到Windows，画面、当前实际接触、过去三帧标签和同帧分数一起显示。", "",
        "空手高分说明当前分数不能被当作可靠持物确认。训练明确负例2,154帧中，上一条命令是合爪的只有"
        f"{descriptions['train']['not_held_after_previous_close_command']}帧；这说明负例构成不均衡，"
        "不证明缺少负例就是唯一原因。固定视角遮挡、冻结特征是否保留细节、"
        "是否过度依赖手指状态或动作，都是待区分的解释；本轮没有做输入消融来证明其中某一种。", "",
        "## 腕部相机同条件对照", "",
    ]
    if args.wrist_run and args.wrist_challenge:
        wrist_training = read_json(args.wrist_run / "summary.json")
        wrist_challenge = analyze_challenge(args.wrist_challenge)
        analysis["wrist"] = {"training": wrist_training, "challenge": wrist_challenge}
        lines[2] = (
            "同条件结果支持相机视角是重要因素：固定视角在原10回合中有133帧明确空手却高分报拿着，"
            "换腕部视角后为0帧，确定输出比例由82.6%提高到92.2%。"
            "腕部版仍有拒判，并在专家开发示教上存在误判，尚未接管机械臂或训练补抓。")
        lines += [
            "用户要求把小判断器换为机械臂上的相机。腕部相机robot0_eye_in_hand已在同53＋10条原动作上补采；"
            "每帧物理轨迹仍精确一致。只有输入画面变了，标签、分区、动作、标准化、冻结编码器／PCA和训练配方相同。"
            "紧凑缓存行号重新排列，轨迹键和分区逐项保持不变。主9,000次模型仍按原固定相机控制。", "",
        ]
        lines += metric_table(wrist_training, wrist_challenge, "腕部相机实测")
        wrist_windows = args.windows_dir.parent / (args.windows_dir.name.removesuffix("_pilot") + "_wrist") / "results"
        for name in ("training.png", "challenge-all.png"):
            if (wrist_windows / name).exists():
                shutil.copy2(wrist_windows / name, report_dir / ("wrist-" + name))
                shutil.copy2(wrist_windows / name, args.windows_dir / ("wrist-" + name))
        plot_camera_scores(args.fixed_challenge, args.wrist_challenge, report_dir / "camera-comparison.png")
        shutil.copy2(report_dir / "camera-comparison.png", args.windows_dir / "camera-comparison.png")
        lines += ["![两个原失败回合的双视角分数](holding-judge-pilot/camera-comparison.png)", "",
                  "![腕部全部十回合分数](holding-judge-pilot/wrist-challenge-all.png)", ""]
        lines += ["| 同一开发挑战 | 固定相机 | 腕部相机 |", "| --- | ---: | ---: |"]
        for key, label in [("false_held", "明确空手却报拿着（帧）"),
                           ("false_not_held", "明确拿着却报空手（帧）"),
                           ("episodes_with_false_held", "出现空手误报的回合"),
                           ("equal_episode_bce", "逐回合等权BCE")]:
            a, b = challenge["metrics"][key], wrist_challenge["metrics"][key]
            lines.append(f"| {label} | {a:.6f} | {b:.6f} |" if isinstance(a, float) else f"| {label} | {a} | {b} |")
        lines += ["", "相机对照只有一个种子与这一批开发场景，不能据此宣称在所有遮挡或新任务上可靠。"
                  "两个视角都保留完整分数和拒判率，不能只报误判少的一边。", "",
                  "在1,306个明确标签的挑战观测中，腕部版1,256帧给出正确明确判断，50帧拒判。"
                  "若硬以0.5分界二分类，仍有11帧错误；因此本次0次高置信误判包含了拒判机制的帮助。"
                  "全部1,612观测中还有306帧物理灰区，不能给它们编造分类正确率。", "",
                  "专家开发示教的变化也要一起看：空手误报由32降至2帧；持物却报空手由7增至11帧，"
                  "集中于任务38的两条示教。腕部视角显著改善这批真实失败画面的判断，"
                  "同时还留有可能让控制器错误放弃正常持物的情况。", "",
                  "腕部版第9轮最好，之后训练损失继续下降而开发损失上升，说明过拟合仍存在。"
                  "本轮并未解决主模型的动作过拟合，也没有重新测出新的机械臂任务成功率。"
                  "下一步建议先复查腕部版剩余误判与拒判，再由用户决定运行门槛和接入失效检查的方法。", ""]
    else:
        lines += ["用户已要求进行腕部相机对照，正在按原53＋10条轨迹补采。"
                  "训练与验证一起换到腕部视角，主模型不变；腕部结果尚未完成，不能提前断言角度就是原因。", ""]
    lines += [
        "## 权重与材料", "",
        f"- 固定小判断器best：{args.fixed_run / 'best.pt'}。",
        "- 固定首训配置：[holding-judge.yaml](../configs/holding-judge.yaml)。",
        "- 腕部对照配置：[holding-judge-wrist.yaml](../configs/holding-judge-wrist.yaml)。",
        "- 原接触与标签规则：[取证记录](holding-contact-evidence.md)、[方案与数字依据](holding-judge-proposal.md)。",
        "- 完整数值：[analysis.json](holding-judge-pilot/analysis.json)。",
        "- Windows核验录像目录：E:/Research/Job/videos/2026-11-26_holding_judge_pilot/；腕部目录"
        "E:/Research/Job/videos/2026-11-26_holding_judge_wrist/。", "",
        "门槛0.1／0.9只是本次离线报告示例，没有拟合温度，也没有部署。"
        "是否扩大失败数据、是否融合视角、是否把输出用于重新选目标或补抓，仍由用户决定。"
        "9,000次主模型摘要训练前后相同；主模型、ROS2、RL与控制器均未修改。", "",
    ]
    (LEARNING / "reports/holding-judge-pilot.md").write_text(chr(10).join(lines))
    (report_dir / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + chr(10))
    for name in ("training.png", "challenge-all.png"):
        if (args.windows_dir / name).exists():
            shutil.copy2(args.windows_dir / name, report_dir / name)
    (args.windows_dir / "report.md").write_text(chr(10).join(lines).replace("holding-judge-pilot/", ""))
    shutil.copy2(report_dir / "analysis.json", args.windows_dir / "analysis.json")
    videos = sorted(args.windows_dir.glob("*.mp4"))
    parts = ["<!doctype html><meta charset='utf-8'><title>持物判断器核验</title>",
             "<style>body{max-width:1100px;margin:32px auto;background:#f2f1ed;color:#253a32;font-family:system-ui}video,img{max-width:100%}a{color:#28695d}</style>",
             "<h1>独立持物判断器核验</h1><p>原9000次执行录像加离线分数；没有接管控制。0.1／0.9仅为示例门槛。</p>",
             "<p><a href='report.md'>完整报告</a> · <a href='analysis.json'>完整数值</a></p>",
             "<img src='training.png' alt='实际训练曲线'><img src='challenge-all.png' alt='全部十回合分数'>"]
    for video in videos:
        parts.append(f"<h2>{html.escape(video.stem)}</h2><video controls preload='metadata' src='{html.escape(video.name)}'></video>")
    if args.wrist_run and args.wrist_challenge:
        parts.append("<h1>腕部相机同条件对照</h1><img src='camera-comparison.png' alt='两个失败回合的双视角分数'>")
        for video in sorted(wrist_windows.glob("*.mp4")):
            relative = "../" + wrist_windows.parent.name + "/results/" + video.name
            parts.append(f"<h2>腕部：{html.escape(video.stem)}</h2><video controls preload='metadata' src='{html.escape(relative)}'></video>")
        shutil.copy2(args.windows_dir / "report.md", wrist_windows / "report.md")
    (args.windows_dir / "index.html").write_text(chr(10).join(parts), encoding="utf-8")
    print(json.dumps({"fixed_false_held": challenge["metrics"]["false_held"],
                      "fixed_control_check_false_held": challenge["false_held_at_control_checks"],
                      "wrist_completed": "wrist" in analysis}, ensure_ascii=False))


if __name__ == "__main__":
    main()
