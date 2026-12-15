"""只读对照 2D RoPE 下两套优化器前 5000 次的训练和留出曲线，核实配方、终点和权重身份。"""

import csv
import hashlib
import json
import math
from pathlib import Path

import matplotlib
import numpy as np
import torch
import yaml

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt

LEARNING = Path(__file__).resolve().parents[1]
RUNS = LEARNING.parent / "wm-robot-lab/outputs"
REPORT = LEARNING / "reports/fresh-restart-20261211/adamw-5000"
CONTROL = "diagnostic-rope2d-adamw-5000-seed7-20261211"
REFERENCE = "fresh-rope2d-muon-stage1-seed7-20261211"
FORMA = LEARNING / "configs/diagnostic-rope2d-adamw-5000-20261211.yaml"
FORMB = LEARNING / "configs/stage-one-fresh-20261211.yaml"
COLORS = ("#BA5726", "#066D67")
INK = "#1D3542"


def digest(path):
    """按文件内容校验权重和配置，仅读取本地已有产物。"""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(file):
    """解析监视器和启动器生成的单份本地记录。"""
    return json.loads(file.read_text(encoding="utf-8"))


def load_log(run):
    """读取前十个相同更新时刻，排除多记、漏记或验证日程错位。"""
    folder = RUNS / "monitor/route-one" / run
    data = [json.loads(line) for line in (folder/"metrics.jsonl").read_text().splitlines()]
    if run == REFERENCE:
        data = [r for r in data if r["step"] <= 5000]
    assert [r["step"] for r in data] == list(range(500, 5001, 500))
    for r in data:
        m = r["metrics"]
        assert all(math.isfinite(v) for v in m.values())
        assert ("val/joint_selection" in m) == (r["step"] > 2000)
        if "val/joint_selection" in m:
            assert math.isclose((m["val/visual"]+m["val/actions"])/2, m["val/joint_selection"])
    return data


def read_checkpoint(path):
    """在 CPU 上打开本机已知训练入口保存的快照，不构造模型或优化器。"""
    return torch.load(path, map_location="cpu", weights_only=False)


def verify(adam):
    """校验独立运行的更新数、学习率、输入清单、参数更新、暂停原因及原主模型完整性。"""
    a, m = RUNS / "route-one" / CONTROL, RUNS / "route-one" / REFERENCE
    meta = read_json(RUNS / "monitor/route-one" / CONTROL / "meta.json")
    assert meta["status"] == "paused" and meta["summary"]["reason"] == "checkpoint_inspection"
    assert meta["total"] == meta["current"] == meta["summary"]["paused_at_step"] == 5000
    assert read_json(a/"process-exit.json")["exit_code"] == 75
    assert sorted(q.name for q in a.glob("*.pt")) == ["best.pt", "inspection_5000.pt", "latest.pt"]
    previous = {"best.pt": "cb12f91368129fcbe291e8dbcc13966d16c0c5a849c62950f8b4ea0f287a0a36",
                "latest.pt": "52a0279bb2d5b54c9f6b4d96d28485e1dc04f7b04b7ed2128ffe802f4e5435d1"}
    assert all(digest(m/k) == v for k, v in previous.items())
    x, y = read_checkpoint(a/"latest.pt"), read_checkpoint(m/"latest.pt")
    x_best, inspected = read_checkpoint(a/"best.pt"), read_checkpoint(a/"inspection_5000.pt")
    assert x["step"] == inspected["step"] == x["schedule"]["last_epoch"] == 5000 and y["step"] == 30000
    assert x["schedule"]["base_lrs"] == [0.0003]
    sx, sy = x["snapshot"], y["snapshot"]
    for k in ("initialization", "initial_checkpoint", "architecture", "labels_sha256", "replay_manifest_sha256",
              "training_tasks", "holding", "recovery_actions_in_training"):
        assert sx[k] == sy[k], k
    assert sx["initialization"] == "random" and sx["initial_checkpoint"] is None
    assert sx["recovery_actions_in_training"] == 0
    assert set(x["normalizer"]) == set(y["normalizer"])
    for k, v in x["normalizer"].items():
        np.testing.assert_array_equal(v, y["normalizer"][k])
    spec, ref = sx["config"], sy["config"]
    assert spec == yaml.safe_load(FORMA.read_text()) and ref == yaml.safe_load(FORMB.read_text())
    assert spec["diagnosis"]["reference_config_sha256"] == digest(FORMB)
    for field in ("model", "holding", "data", "selection", "labels", "eval"):
        assert spec[field] == ref[field]
    assert spec["train"] == dict(ref["train"], optimizer={"name": "adamw"})
    assert digest(Path(spec["holding"]["checkpoint"])) == spec["holding"]["sha256"]
    assert x["model"].keys() == y["model"].keys() == inspected["model"].keys() == x_best["model"].keys()
    for name, value in x["model"].items():
        assert value.shape == y["model"][name].shape and torch.equal(value, inspected["model"][name])
        assert torch.isfinite(value).all() and torch.isfinite(x_best["model"][name]).all()
    winner = min(adam[4:], key=lambda r: r["metrics"]["val/joint_selection"])
    assert x_best["step"] == x["best_step"] == winner["step"]
    assert x_best["joint_validation"] == winner["metrics"]["val/joint_selection"]
    for k, v in inspected["validation"].items():
        assert v == adam[-1]["metrics"]["val/"+k]
    opt = x["optimizer"]
    group, = opt["param_groups"]
    assert group["betas"] == (0.9, 0.999) and group["eps"] == 1e-8 and group["weight_decay"] == 0.05
    assert math.isclose(group["lr"], 0.0003 * (0.1 + 0.45 * (1 + math.cos(math.pi * 5000 / 30000))))
    counts = [int(item["step"]) for item in opt["state"].values()]
    assert len(group["params"]) == len(counts) == 98 and set(counts) == {3000, 5000}
    return {"effective_updates": x["step"], "goal_and_steps_only": 2000, "joint_flow": 3000,
            "reference_config": digest(FORMB), "control_config": digest(FORMA), "unchanged_reference": previous,
            "seed": spec["train"]["seed"], "matched_data_labels_normalizer_holding": True,
            "parameter_tensors_by_AdamW_step": {str(k): counts.count(k) for k in sorted(set(counts))},
            "frozen_holding_checkpoint": spec["holding"]["sha256"], "lr_after_5000": group["lr"],
            "elapsed_seconds": adam[-1]["time"], "best_update": x["best_step"], "best_joint": x["best"],
            "end_reason": meta["summary"]["reason"], "simulations": 0,
            "weights": {f.name: digest(f) for f in sorted(a.glob("*.pt"))}}


def style():
    """选择可用中文字体和报告图面配色，数值全部读取本次保存的文件。"""
    for path in [Path("/mnt/c/Windows/Fonts/msyh.ttc"), Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]:
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#D8E0E3", "axes.labelcolor": INK,
                         "xtick.color": "#4B6371", "ytick.color": "#4B6371", "text.color": INK,
                         "axes.titlecolor": INK, "font.size": 10})


def draw_losses(muon, adam):
    """分别画训练与留出误差，横轴只画联合阶段实际存在的六个验证点。"""
    style()
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.85))
    fig.subplots_adjust(left=.06, right=.932, top=.77, bottom=.17, wspace=.24)
    fig.text(.036, .91, "同样的 2D RoPE，换回全 AdamW 后，联合生成学得更快", fontsize=17, weight="bold")
    fig.text(.037, .84, "横轴为有效更新次数，纵轴为流速度均方误差，越低越好。前 2,000 次只训练目标和步数。", fontsize=10)
    for axis, metric, title in zip(axes, ["actions","visual"], ["动作生成","视觉特征生成"]):
        axis.set_title(title, loc="left", fontsize=12, pad=9)
        axis.set_ylim(0, 2.05)
        axis.set_xlim(2430, 5070)
        axis.set_yticks(np.arange(0,2.1,.5))
        axis.set_xticks(np.arange(2500,5001,500))
        axis.tick_params(length=0,pad=6)
        axis.grid(axis="y",color="#E2E8EB")
        for idx, series in enumerate([muon, adam]):
            for split in ("train", "val"):
                xs = [v["step"] for v in series[4:]]
                ys = [v["metrics"][split+"/"+metric] for v in series[4:]]
                name = ("Muon 主干", "全 AdamW")[idx] + (" · 训练" if split=="train" else " · 留出")
                axis.plot(xs, ys, color=COLORS[idx], ls="--" if split=="train" else "-",
                          alpha=.67 if split=="train" else 1, marker=None if split=="train" else "o",
                          linewidth=1.9 if split=="train" else 2.6, ms=5, label=name)
                if split == "val":
                    axis.annotate(f"{ys[-1]:.3f}", (xs[-1],ys[-1]), (8,0), textcoords="offset points",
                                  va="center", color=COLORS[idx], fontsize=11, weight="bold", annotation_clip=False)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.savefig(REPORT/"optimizer-comparison.png", dpi=160, facecolor="white")
    plt.close(fig)


def main():
    """在检查点已按计划暂停后导出曲线和核验摘要，绝不触发续训或仿真。"""
    REPORT.mkdir(exist_ok=True, parents=True)
    muon, adam = load_log(REFERENCE), load_log(CONTROL)
    audit = verify(adam)
    rows = [{"optimizer": key, "step": r["step"], "elapsed": r["time"], **r["metrics"]}
            for key, series in (("muon_backbone",muon),("adamw_all",adam)) for r in series]
    with (REPORT/"matched-metrics.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key in ("train/actions","val/actions","train/visual","val/visual","val/goal",
                "val/steps_within_2","val/over_32_accuracy","val/steps","val/joint_selection"):
        y, x = [r[-1]["metrics"][key] for r in (muon,adam)]
        audit[key] = {"muon": y, "adamw": x, "relative_change": (x-y)/y}
    draw_losses(muon, adam)
    (REPORT/"training-audit.json").write_text(json.dumps(audit, indent=2)+"\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
