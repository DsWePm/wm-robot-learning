"""汇总历史 WM v1 的多种变体与随机种子结果，生成误差表和预测曲线。

python3 ~/Job/learning/scripts/summarize_wm_v1.py          # 系统 python3 + numpy + matplotlib 即可

读 learning/reports/wm-v1/eval_*.json（superseded/ 里的作废结果不读）；
写 learning/reports/wm-v1/summary.json、summary.md（表）和 fig_*.png（图）。"""
import json
from pathlib import Path

import numpy as np

REP = Path("/home/denni/Job/learning/reports/wm-v1")
GROUPS = [("mse", "均方误差（主模型）", [f"mse_seed{s}" for s in range(3)]),
          ("demo_only", "只用示教", [f"demo_only_seed{s}" for s in range(3)]),
          ("diffusion", "扩散", [f"diffusion_seed{s}" for s in range(3)]),
          ("delta", "预测变化量", [f"delta_seed{s}" for s in range(3)]),
          ("intentbest", "意图最好的权重", [f"mse_seed{s}_intentbest" for s in range(3)]),
          ("ensemble", "3 个种子的集成", ["ensemble_mse_seed0+mse_seed1+mse_seed2"])]


def load(name):
    """读取指定历史评估 JSON，缺失结果返回空值供汇总跳过。"""
    p = REP / f"eval_{name}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def get(d, path):
    """按点分隔路径提取嵌套字典或列表中的结果。"""
    for k in path.split("."):
        d = d[k] if isinstance(k, str) and not k.lstrip("-").isdigit() else d[int(k)]
    return d


def stat(vals, nd=3):
    """计算不同种子的均值、最小值与最大值，并按指定精度呈现。"""
    v = np.array(vals, dtype=float)
    if len(v) == 1:
        return {"mean": round(float(v[0]), nd), "min": round(float(v[0]), nd), "max": round(float(v[0]), nd), "n": 1}
    return {"mean": round(float(v.mean()), nd), "min": round(float(v.min()), nd), "max": round(float(v.max()), nd), "n": len(v)}


METRICS = [  # (键, 说明, 路径, 小数位)
    ("tf_replay", "一步误差·示教重放", "teacher_forced.replay.img", 4),
    ("tf_branch", "一步误差·分支", "teacher_forced.branch.img", 4),
    ("tf_bc", "一步误差·BC 前缀", "teacher_forced.bc_prefix.img", 4),
    ("tf_state", "一步状态误差·分支", "teacher_forced.branch.state", 4),
    ("intent", "意图·连续动作误差（示教重放）", "teacher_forced.replay.intent_cont", 4),
    ("grip", "意图·夹爪正确率（示教重放）", "teacher_forced.replay.grip_acc", 3),
    ("demo_r1", "示教滚动·第 1 步 / 复制", "demo_rollout.given_actions.img_ratio_to_copy_by_step.0", 3),
    ("demo_r16", "示教滚动·第 16 步 / 复制", "demo_rollout.given_actions.img_ratio_to_copy_by_step.15", 3),
    ("demo_cm16", "示教滚动·第 16 步末端误差 cm", "demo_rollout.given_actions.eef_cm_by_step.15", 2),
    ("patha_r16", "路 A·第 16 步 / 复制", "demo_rollout.path_a.img_ratio_to_copy_by_step.15", 3),
    ("patha_cm16", "路 A·第 16 步末端误差 cm", "demo_rollout.path_a.eef_cm_by_step.15", 2),
    ("br_e1", "分支滚动·第 1 步误差", "branches.img_by_step.0", 4),
    ("br_e16", "分支滚动·第 16 步误差", "branches.img_by_step.15", 4),
    ("br_e48", "分支滚动·第 48 步误差", "branches.img_by_step.47", 4),
    ("br_single48", "分支滚动·第 48 步误差（单次采样 / 单个模型）", "branches.img_single_sample_by_step.47", 4),
    ("br_cm48", "分支滚动·第 48 步末端误差 cm", "branches.eef_cm_by_step.47", 2),
    ("match_img", "配对辨认·画面（随机 0.25）", "branches.match_acc.img", 3),
    ("match_eef", "配对辨认·末端（随机 0.25）", "branches.match_acc.eef", 3),
    ("bowl_pair", "碗抬起·成对排序（随机 0.5）", "branches.bowl.pair_acc_wm", 3),
    ("bowl_corr", "碗抬起高度·与真实的相关", "branches.bowl.rise_corr_wm_vs_true", 3),
    ("sens_translate", "敏感度·平移（比值）", "branches.sensitivity_k16.translate.norm_ratio_median", 3),
    ("sens_gripper", "敏感度·夹爪翻转（比值）", "branches.sensitivity_k16.gripper.norm_ratio_median", 3),
    ("cos_translate", "敏感度·平移（余弦）", "branches.sensitivity_k16.translate.cos_median", 3),
    ("cos_gripper", "敏感度·夹爪翻转（余弦）", "branches.sensitivity_k16.gripper.cos_median", 3),
    ("calib_within", "可信度·同一步内离散与误差的秩相关", "branches.calibration.spearman_within_step_mean_k16", 3),
    ("calib_all", "可信度·全部点的秩相关", "branches.calibration.spearman_spread_vs_error_k16", 3),
]
COPY = [("tf_replay", "teacher_forced.replay.copy_img"), ("tf_branch", "teacher_forced.branch.copy_img"),
        ("tf_bc", "teacher_forced.bc_prefix.copy_img"), ("br_e1", "branches.copy_img_by_step.0"),
        ("br_e16", "branches.copy_img_by_step.15"), ("br_e48", "branches.copy_img_by_step.47"),
        ("br_cm48", "branches.copy_eef_cm_by_step.47"), ("demo_cm16", "demo_rollout.given_actions.copy_eef_cm_by_step.15")]


def main():
    """组织本文件执行流程：汇总历史 WM v1 的多种变体与随机种子结果，生成误差表和预测曲线。"""
    res, curves = {}, {}
    ref = load("mse_seed0")
    res["copy"] = {k: round(float(get(ref, p)), 4) for k, p in COPY}
    res["bowl_probe_on_true_frames"] = ref["branches"]["bowl"]["pair_acc_probe_on_true_frames"]
    for key, label, names in GROUPS:
        ds = [d for d in (load(n) for n in names) if d is not None]
        if not ds:
            continue
        row = {"label": label, "n_models": len(ds)}
        for mk, _, path, nd in METRICS:
            vals = []
            for d in ds:
                try:
                    vals.append(get(d, path))
                except (KeyError, IndexError, TypeError):
                    pass
            if vals:
                row[mk] = stat(vals, nd)
        res[key] = row
        curves[key] = {"branch": np.mean([d["branches"]["img_by_step"] for d in ds], 0).tolist(),
                       "demo": np.mean([d["demo_rollout"]["given_actions"]["img_by_step"] for d in ds], 0).tolist(),
                       "path_a": np.mean([d["demo_rollout"]["path_a"]["img_by_step"] for d in ds], 0).tolist()}
        if all("calibration" in d["branches"] for d in ds):
            curves[key]["spread"] = np.mean([d["branches"]["calibration"]["spread_by_step"] for d in ds], 0).tolist()
            curves[key]["err_by_spread_quartile"] = np.mean([d["branches"]["calibration"]["error_by_spread_quartile_k16"] for d in ds], 0).tolist()
    curves["copy"] = {"branch": ref["branches"]["copy_img_by_step"], "demo": ref["demo_rollout"]["given_actions"]["copy_img_by_step"]}
    (REP / "summary.json").write_text(json.dumps({"table": res, "curves": curves}, ensure_ascii=False, indent=1), encoding="utf-8")

    keys = [g[0] for g in GROUPS if g[0] in res]
    lines = ["| 指标 | 复制当前帧 | " + " | ".join(res[k]["label"] for k in keys) + " |",
             "|---|---|" + "---|" * len(keys)]
    copy = res["copy"]
    for mk, label, _, nd in METRICS:
        cells = []
        for k in keys:
            s = res[k].get(mk)
            if s is None:
                cells.append("—")
            elif s["n"] == 1:
                cells.append(f"{s['mean']:.{nd}f}")
            else:
                cells.append(f"{s['mean']:.{nd}f}（{s['min']:.{nd}f}–{s['max']:.{nd}f}）")
        c = copy.get(mk)
        lines.append(f"| {label} | {'—' if c is None else c} | " + " | ".join(cells) + " |")
    (REP / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    plot(curves, res)


def plot(curves, res):
    """用无窗口绘图后端保存历史多步误差曲线。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    cjk = "/mnt/c/Windows/Fonts/simsun.ttc"                                           # WSL 里没有中文字体，借用 Windows 的宋体
    font_manager.fontManager.addfont(cjk)
    plt.rcParams.update({"font.size": 12, "font.family": ["DejaVu Serif", font_manager.FontProperties(fname=cjk).get_name()],   # 西文 DejaVu，中文回落到宋体
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    col = {"copy": "#000000", "mse": "#0072B2", "demo_only": "#E69F00", "diffusion": "#009E73", "delta": "#CC79A7",
           "ensemble": "#56B4E9", "intentbest": "#999999"}
    sty = {"copy": "--", "ensemble": "-.", "intentbest": ":"}
    lab = {"copy": "复制当前帧"} | {k: res[k]["label"] for k in res if isinstance(res[k], dict) and "label" in res[k]}
    for which, xlabel, fname in (("branch", "往后预测的步数（测试分支，自己的动作）", "fig_branch_rollout.png"),
                                 ("demo", "往后预测的步数（测试示教，给定真实动作）", "fig_demo_rollout.png")):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for k in ("copy", "mse", "demo_only", "diffusion", "delta", "ensemble"):
            if k in curves and which in curves[k]:
                y = curves[k][which]
                ax.plot(np.arange(1, len(y) + 1), y, sty.get(k, "-"), color=col[k], lw=2, label=lab[k])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("画面特征误差（均方）")
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=10)
        fig.tight_layout()
        fig.savefig(REP / fname, dpi=200)
        plt.close(fig)
    print("图：fig_branch_rollout.png、fig_demo_rollout.png")


if __name__ == "__main__":
    main()
