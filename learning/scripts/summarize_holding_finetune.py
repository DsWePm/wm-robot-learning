"""核对已结束的持物接入微调，导出真实损失曲线与Windows报告，更新学习记录；不追加训练或仿真。"""

import argparse
import hashlib
import html
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch

LEARNING = Path(__file__).resolve().parents[1]
ROOT = LEARNING.parent
FONT = "/mnt/c/Windows/Fonts/msyh.ttc"


def digest(path):
    """流式计算报告所引用的权重或配置摘要。"""
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def read_json(path):
    """读取已经原子写入的训练记录，不接触运行中的模型对象。"""
    return json.loads(path.read_text())


def verify_result(run):
    """核对正常结束状态、最优／最后权重、源文件快照和冻结文件，防止把准备任务当正式结果。"""
    summary, history, protocol = (read_json(run / name) for name in ("summary.json", "history.json", "protocol.json"))
    if summary["status"] not in {"done", "early_stopped"} or summary["additional_steps"] <= 0:
        raise ValueError("本轮尚未正常结束，不能发布为已完成训练。")
    if summary["shutdown_requested"] or summary["shutdown_triggered"]:
        raise ValueError("用户撤销关机，本轮不应带关机要求。")
    for name in ("best", "latest"):
        if digest(run / f"{name}.pt") != summary[f"{name}_sha256"]:
            raise ValueError(f"{name}权重摘要不符。")
    if digest(run / "config.yaml") != protocol["approved_config_sha256"]:
        raise ValueError("归档配置与实际开训配置不符。")
    for source, expected in protocol["source_sha256"].items():
        if digest(run / Path(source).name) != expected:
            raise ValueError(f"训练源码快照变化：{source}")
    config = protocol["config"]
    if digest(config["baseline"]["checkpoint"]) != summary["main_baseline_sha256_after"]:
        raise ValueError("9000参考权重发生变化。")
    if digest(config["holding"]["checkpoint"]) != summary["frozen_holding_sha256_after"]:
        raise ValueError("冻结腕部判断器发生变化。")
    if history[-1]["additional_step"] != summary["additional_steps"]:
        raise ValueError("结束步数与最后一次验证不一致。")
    return summary, history, protocol


def inspect_projection(run, protocol):
    """只读检查持物投影是否被更新及所选权重是否仍等于原9000模型，不把非零权重当作任务成功。"""
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    latest = torch.load(run / "latest.pt", map_location="cpu", weights_only=False)
    baseline = torch.load(protocol["config"]["baseline"]["checkpoint"], map_location="cpu", weights_only=False)
    unchanged = all(torch.equal(best["model"][name], value) for name, value in baseline["model"].items())
    return {
        "best_projection_weight_l2": float(best["model"]["holding_projection.weight"].float().norm()),
        "best_projection_bias_l2": float(best["model"]["holding_projection.bias"].float().norm()),
        "latest_projection_weight_l2": float(latest["model"]["holding_projection.weight"].float().norm()),
        "latest_projection_bias_l2": float(latest["model"]["holding_projection.bias"].float().norm()),
        "selected_shared_weights_equal_9000": unchanged,
    }


def render_curves(history, summary, output):
    """展示固定验证随机流的四项损失及选权重评分，训练曲线是每500更新区间平均。"""
    font_manager.fontManager.addfont(FONT)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=FONT).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    x = [row["additional_step"] for row in history]
    fig, ax = plt.subplots(figsize=(10, 4.2), constrained_layout=True)
    ax.plot(x, [row["joint_selection"] for row in history], color="#b85c38", marker="o", label="开发联合评分")
    ax.axhline(history[0]["joint_selection"], color="#28695d", linestyle="--", label="原9000权重接入基线")
    ax.scatter([summary["best_additional_step"]], [summary["best_joint_selection"]], color="#28695d", s=60, zorder=3)
    ax.set(xlabel="本轮新增参数更新次数", ylabel="J＝（视觉flow＋动作flow）／2；越低越好",
           title=f"持物接入微调：最优新增{summary['best_additional_step']}次，结束于{summary['additional_steps']}次")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.savefig(output / "selection.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for axis, key, title in zip(axes.flat, ("goal", "steps", "visual", "actions"),
                                ("目标特征MSE", "剩余步类别交叉熵", "未来视觉flow速度MSE", "未来动作flow速度MSE")):
        axis.plot(x, [row["validation"][key] for row in history], color="#b85c38", marker=".", label="开发：固定噪声全窗口")
        train_rows = [row for row in history if key in row["train"]]
        axis.plot([row["additional_step"] for row in train_rows], [row["train"][key] for row in train_rows],
                  color="#28695d", marker=".", label="训练：每500更新区间平均")
        axis.set(xlabel="本轮新增更新次数", ylabel=title, title=title)
        axis.grid(alpha=0.2)
        axis.legend(fontsize=8)
    fig.savefig(output / "losses.png", dpi=150)
    plt.close(fig)


def publish(run, windows):
    """保存完成报告、逐次指标和图像，记录局限，保持原基线和所有训练权重不变。"""
    summary, history, protocol = verify_result(run)
    projection = inspect_projection(run, protocol)
    output = LEARNING / "reports/route-one-holding-training"
    output.mkdir(parents=True, exist_ok=True)
    windows.mkdir(parents=True, exist_ok=True)
    render_curves(history, summary, output)
    initial, last = history[0], history[-1]
    best = next(row for row in history if row["additional_step"] == summary["best_additional_step"])
    rows = [("初始（本轮最优）" if summary["best_additional_step"] == 0 else "初始", initial)]
    if summary["best_additional_step"] != 0:
        rows.append(("本轮最优", best))
    if summary["additional_steps"] != summary["best_additional_step"]:
        rows.append(("最后", last))
    best_is_initial = summary["best_additional_step"] == 0
    conclusion = (
        "本轮没有在已定开发联合评分上超过9000参考权重，best保留新增第0次。新增训练确实完成，"
        "但所选best的主模型权重仍等于原9000，新增持物投影仍为零，不能说best已经学会使用持物判断。"
        if best_is_initial else
        f"本轮开发联合评分取得改善，best为新增第{summary['best_additional_step']}次。"
        "这只是离线监督误差的改善，是否能在真实闭环中更好发现漏抓、重新抓取尚未测量。")
    lines = [
        "# 路线一持物判断接入：主模型微调结果", "", conclusion, "",
        f"训练已结束：状态{summary['status']}，本轮新增{summary['additional_steps']}次参数更新，"
        f"耗时{summary['seconds']/60:.2f}分钟，最佳新增{summary['best_additional_step']}次。Windows保持开机，未发送关机指令。", "",
        "## 本轮实际训练了什么", "",
        "9000主模型权重初始化，主Transformer、目标头、步数头、视觉动作联合Flow Matching头及新增持物投影参与更新。"
        "腕部判断器第9轮best、ResNet18、PCA和标准化冻结；判断器分数由固定缓存提供，不参与动作损失反向传播。", "",
        "固定相机继续提供主视觉。腕部相机经相同冻结编码器和独立判断器提供p；c=1当p≤0.1或p≥0.9，否则0。"
        "每个真实历史帧的[p,c]经2→256投影加到原机械臂状态令牌，原每帧18令牌布局保持不变。"
        "预测目标、长度和联合生成头从第一步一起微调，没有重跑2000步预热。", "",
        "原43训练／10开发示教，4627／1188窗口，完整示教尾段保持保留，没有加入D4扰动动作或新恢复数据。"
        "已核对补抓教材仍只有一条原有训练示教；69个窗口不是69次独立补抓。", "",
        "## 实际数值", "",
        "| 权重 | 新增更新 | 联合评分J | 视觉flow误差 | 动作flow误差 | 目标误差 | 步数交叉熵 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, row in rows:
        v = row["validation"]
        lines.append(f"| {label} | {row['additional_step']} | {row['joint_selection']:.6f} | "
                     f"{v['visual']:.6f} | {v['actions']:.6f} | {v['goal']:.6f} | {v['steps']:.6f} |")
    lines += [
        "", "误差在标准化特征／动作空间计算，不是机械臂厘米误差或任务成功率。"
        "训练曲线按每500次更新区间平均，开发曲线是固定随机流下完整1188窗口，二者不能当作同一批输入的逐帧比较。", "",
        "![开发联合评分](route-one-holding-training/selection.png)", "",
        "![四项训练与开发误差](route-one-holding-training/losses.png)", "",
        "## 损失和停止规则", "",
        "L=0.5L_goal+0.5L_steps+L_visual_flow+L_action_flow。目标项为示教目标特征MSE，"
        "步数项为剩余步类别交叉熵，两个flow项为有效未来控制步上的速度MSE；不额外计算持物分类损失。"
        "主窗口按原方式均匀抽样，目标／步数按窗口数、flow按有效未来步数加权。没有RL奖励。", "",
        "AdamW固定学习率3e−5、衰减0.05、有效batch32／microbatch32、验证batch16、AMP、梯度裁剪1、seed7；"
        "零预热、最多新增5000次。先验证第0次接入基线，再每500次验证；"
        "J=(L_visual_flow,val+L_action_flow,val)/2严格降低才更新best，连续8次未降低早停。", "",
        "本次结束原因：" + ("连续8次验证未超过最好评分，按已确认规则早停。" if summary["status"] == "early_stopped" else "达到已确认的新增5000次上限。"), "",
        "## 新输入是否真的更新过", "",
        f"最后权重的持物投影范数：weight={projection['latest_projection_weight_l2']:.8f}，"
        f"bias={projection['latest_projection_bias_l2']:.8f}；"
        f"所选best对应范数：weight={projection['best_projection_weight_l2']:.8f}，bias={projection['best_projection_bias_l2']:.8f}。", "",
        "非零只证明参数被更新，不能证明它在新场景中正确利用持物判断，更不能替代补抓闭环验证。"
        "本轮没有新增仿真回合、恢复成功率或真实机器人测试；原8/10是旧9000权重的既有结果。", "",
        "## 后续判断", "",
        "本轮没有做相同微调配方下“有／无持物输入”的消融，不能据此判定判断信息本身没有价值。"
        "当前评分评价的是在示教目标条件下的离线flow误差；真实执行还涉及模型自己选目标。"
        "需要新的闭环或对照实验才能回答实际补抓是否改善，这些实验本轮没有追加。", "",
        "如果选中的best仍是第0次，应保留9000参考结果，并将最后权重作为诊断材料；"
        "本轮没有证据支持继续同一配方加时。正确失败恢复示教仍少，下一步建议优先补足这类教材，"
        "再由用户决定数据范围、训练改动和闭环验证，不自动追加实验。", "",
        "## 文件与核验", "",
        f"- 本轮输出目录：{run}。",
        f"- 本轮best：{run / 'best.pt'}。",
        f"- 本轮latest：{run / 'latest.pt'}。",
        "- [正式配置](../configs/route-one-holding-finetune.yaml)。",
        "- [完整指标与投影核验](route-one-holding-training/result.json)。",
        "- [接入流程与数据限制](route-one-holding-integration.md)。",
        f"- Windows查阅材料：{windows}。", "",
        "原9000参考文件和冻结腕部判断器摘要均已核对，未改写。关机撤销持续有效。", "",
    ]
    report = "\n".join(lines)
    (LEARNING / "reports/route-one-holding-training.md").write_text(report)
    result = {"summary": summary, "history": history, "projection": projection, "artifact_checks_passed": True}
    (output / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    for name in ("selection.png", "losses.png", "result.json"):
        shutil.copy2(output / name, windows / name)
    for name in ("summary.json", "history.json", "protocol.json", "config.yaml"):
        shutil.copy2(run / name, windows / name)
    (windows / "report.md").write_text(report.replace("route-one-holding-training/", ""))
    body = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>持物接入微调结果</title>
<style>body{{max-width:1100px;margin:36px auto;background:#f2f1ed;color:#263e35;font-family:system-ui;line-height:1.8}}img{{max-width:100%}}a{{color:#28695d}}</style>
<h1>路线一持物接入微调</h1><p>{html.escape(conclusion)}</p>
<p>本轮新增{summary['additional_steps']}次更新；最佳新增{summary['best_additional_step']}次；保持开机。</p>
<p><a href="report.md">完整报告</a> · <a href="result.json">完整数值</a> · <a href="config.yaml">实际配置</a></p>
<img src="selection.png" alt="开发联合评分"><img src="losses.png" alt="四项损失">
</html>"""
    (windows / "index.html").write_text(body)
    print(json.dumps({"status": summary["status"], "best_additional_step": summary["best_additional_step"],
                      "additional_steps": summary["additional_steps"], "projection": projection,
                      "report": str(LEARNING / "reports/route-one-holding-training.md"),
                      "windows": str(windows)}, ensure_ascii=False, indent=2))
    return result


def main():
    """仅汇总已完成结果，结果缺失或校验失败时停止，不自行训练、测试或关机。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--windows-dir", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    publish(args.run, args.windows_dir)


if __name__ == "__main__":
    main()
