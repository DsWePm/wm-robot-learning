"""只读历史训练曲线，比较不同验证指标作为早停依据时会保留的权重位置。

只读训练时记下的曲线（每 500 步一次，固定的 2,048 个验证窗口），不重新训练。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/plot_wm_early_stop.py

输出：learning/reports/wm-v1/early_stop_rule.json、fig_early_stop.png。"""
import csv
import json
from pathlib import Path

ROOT = Path("/home/denni/Job")
CURVES = ROOT / "wm-robot-lab/outputs/wm-v1/curves"
META = ROOT / "wm-robot-lab/outputs/monitor/wm-v1"
REP = ROOT / "learning/reports/wm-v1"
PATIENCE = 8                       # 与 configs/wm-v1.yaml 相同：连续 8 次评估（4,000 步）没变好就停
RULES = {"total": lambda x: x["val_total"], "dyn": lambda x: x["val_img"] + x["val_state"]}


def load(name):
    """读取指定历史模型每次验证的 CSV 指标。"""
    with open(CURVES / f"{name}.csv", encoding="utf-8") as fh:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def simulate(curve, key):
    """与 train_wm.py 同样的规则：变好就记下这一步并清零计数，否则计数 + 1，到 PATIENCE 就停。返回（留下的步数，停下的步数）。"""
    best, best_step, bad = float("inf"), None, 0
    for r in curve:
        v = key(r)
        if v < best:
            best, best_step, bad = v, int(r["step"]), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                return best_step, int(r["step"])
    return best_step, int(curve[-1]["step"])


def main():
    """组织本文件执行流程：只读历史训练曲线，比较不同验证指标作为早停依据时会保留的权重位置。"""
    out = {}
    for seed in (0, 1, 2):
        name = f"mse_seed{seed}"
        c = load(name)
        at = {int(r["step"]): r for r in c}
        copy = json.loads((META / name / "meta.json").read_text(encoding="utf-8"))["meta"]["copy_baseline_val_img"]
        res = {"copy_val_img": copy, "intent_best_step": int(min(c, key=lambda r: r["val_intent"])["step"])}
        for rule, key in RULES.items():
            keep, stop = simulate(c, key)
            res[rule] = {"keep_step": keep, "stop_step": stop, "val_img": round(at[keep]["val_img"], 4),
                         "val_intent": round(at[keep]["val_intent"], 4)}
        out[name] = res
        print(name, res)
    (REP / "early_stop_rule.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    plot(load("mse_seed0"), out["mse_seed0"])


def plot(c, res):
    """使用无窗口绘图后端保存早停规则对照图。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    cjk = "/mnt/c/Windows/Fonts/simsun.ttc"                                           # WSL 里没有中文字体，借用 Windows 的宋体
    font_manager.fontManager.addfont(cjk)
    plt.rcParams.update({"font.size": 12, "font.family": ["DejaVu Serif", font_manager.FontProperties(fname=cjk).get_name()],
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": False})
    steps = [r["step"] for r in c]
    k_tot, k_dyn, k_int = res["total"]["keep_step"], res["dyn"]["keep_step"], res["intent_best_step"]
    panels = (("(a) 验证画面误差", "val_img", "#0072B2"), ("(b) 验证意图损失", "val_intent", "#E69F00"),
              ("(c) 验证总损失 = 画面 + 状态 + 意图", "val_total", "#000000"))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    for ax, (title, key, col) in zip(axes, panels):
        ax.plot(steps, [r[key] for r in c], color=col, lw=2)
        ax.set_xscale("log")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("训练步数（对数刻度）")
        for s, sty, lab in ((k_tot, "--", f"按总损失会留下：第 {k_tot} 步"), (k_dyn, "-", f"按动力学留下：第 {k_dyn} 步")):
            ax.axvline(s, color="#CC79A7", ls=sty, lw=1.3, label=lab)
    axes[0].axhline(res["copy_val_img"], color="#666666", ls=":", lw=1.5, label=f"复制当前帧 {res['copy_val_img']:.4f}")
    axes[1].axvline(k_int, color="#009E73", ls="-.", lw=1.3, label=f"意图最好：第 {k_int} 步")
    for ax in axes[:2]:
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(REP / "fig_early_stop.png", dpi=200)
    plt.close(fig)
    print("图：fig_early_stop.png")


if __name__ == "__main__":
    main()
