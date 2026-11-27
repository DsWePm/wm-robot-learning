"""运行历史单回合小样本 BC 拟合及标签错位／乱序对照，检查基础训练链路。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/run_bc_overfit.py                       # 主实验：配置里的学习率，200 次更新
    bash scripts/run.sh python ~/Job/learning/scripts/run_bc_overfit.py --steps 1000 --lr 1e-3 --tag diag   # 补充诊断（超过 200 步的上限，只用来排除"实现有 bug"的怀疑）

为什么要做：一个正确的学习流程，应当能在极小的数据上把损失降得很低。降不下去，说明标签、归一化、梯度、学习率里有问题；
降下去了，只说明"流程是通的"，**不说明策略有用**——它背下的是训练数据，没有任何闭环成功率。
只加载训练分区；验证、测试分区不参与，也不用验证结果调参。"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
import bc_policy as bp
import data_windows as dw
import prediction_baselines as pb
import train_bc as tb

ROOT = tb.ROOT
OUT_BASE = ROOT / "wm-robot-lab/outputs/bc-overfit"
REP_BASE = ROOT / "learning/reports/bc-overfit"
NAMES = ["a0(dx)", "a1(dy)", "a2(dz)", "a3(droll)", "a4(dpitch)", "a5(dyaw)", "a6(gripper)"]


def pick_episodes(parts, table):
    """规则（事先定好）：每个任务取"编号最小的训练 episode"，共 2 条。"""
    by_task = {}
    for e in parts["train"]:
        by_task.setdefault(int(table.task[table.first_row[e]]), []).append(e)
    return [min(v) for _, v in sorted(by_task.items())]


def main():
    """组织本文件执行流程：运行历史单回合小样本 BC 拟合及标签错位／乱序对照，检查基础训练链路。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=None, help="不写则用 configs/bc.yaml 里的学习率")
    ap.add_argument("--tag", default="", help="输出子目录名；主实验留空")
    ap.add_argument("--device", default="cpu", help="默认 CPU：数据很小，且更容易复现")
    ap.add_argument("--control", choices=["none", "shift", "shuffle"], default="none",
                    help="对照实验：shift=标签错位一帧（用 a_{t+1} 当 a_t 的标签），shuffle=标签随机打乱。只记录损失，用来说明'能过拟合'抓不到哪类错误")
    a = ap.parse_args()
    tag = a.tag or ("" if a.control == "none" else f"control-{a.control}")
    out, rep = (OUT_BASE / tag, REP_BASE / tag) if tag else (OUT_BASE, REP_BASE)
    out.mkdir(parents=True, exist_ok=True)
    rep.mkdir(parents=True, exist_ok=True)

    cfg = tb.load_config()
    if a.lr is not None:
        cfg["optim"]["lr"] = a.lr
    tb.set_seed(cfg["seed"])
    table = dw.load_table()
    bundle = tb.build_data(cfg, partitions=("train",))                        # 只加载训练分区
    chosen = pick_episodes(bundle["parts"], table)
    D = bundle["data"]["train"]
    mask = np.isin(D["episode"], chosen)                                      # 保持表里的原始顺序：固定顺序，不 shuffle
    X, Y = D["X"][mask], D["Y"][mask]
    rows = D["rows"][mask]
    ep, fr = D["episode"][mask], D["frame"][mask]
    if a.control == "shift":                                                  # 标签错位：每个 episode 内，第 t 帧的标签换成第 t+1 帧的（最后一帧保持不变）
        Y = Y.clone()
        for e in chosen:
            idx = np.where(ep == e)[0]
            Y[idx[:-1]] = Y[idx[1:]].clone()
    elif a.control == "shuffle":                                              # 标签随机打乱（固定种子）
        Y = Y[torch.as_tensor(np.random.default_rng(0).permutation(len(Y)))]
    print(f"选中训练 episode {chosen}，共 {len(X)} 帧（{ {int(e): int((ep == e).sum()) for e in chosen} }）；学习率 {cfg['optim']['lr']}，更新 {a.steps} 次，设备 {a.device}")

    model = tb.build_model(cfg).to(a.device)
    opt = tb.build_optimizer(cfg, model)
    batch = (X, Y)                                                            # 全部样本一个 batch：固定、无随机
    t0 = time.perf_counter()
    hist = tb.train_loop(model, opt, [batch], cfg, a.device, a.steps, log=None)
    secs = time.perf_counter() - t0
    for k in (1, 10, 50, 100, a.steps):
        if k <= len(hist):
            h = hist[k - 1]
            print(f"  step {k:>4}: loss {h['loss']:.4f}（连续 {h['loss_cont']:.4f}，夹爪 {h['loss_grip']:.4f}）梯度范数 {h['grad_norm']:.3f}")

    # ---- 保存损失曲线、checkpoint
    for d in (out, rep):
        with open(d / "loss.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["step", "loss", "loss_cont", "loss_grip", "grad_norm"], lineterminator="\n")
            w.writeheader()
            w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in h.items()} for h in hist])
    if a.control != "none":                                                   # 对照实验只记录损失，不画图、不比较动作
        ctl = {"control": a.control, "episodes": [int(e) for e in chosen], "n_frames": int(len(X)), "steps": a.steps, "lr": cfg["optim"]["lr"],
               "loss_first": hist[0]["loss"], "loss_last": hist[-1]["loss"], "ratio_last_over_first": hist[-1]["loss"] / hist[0]["loss"]}
        for d in (out, rep):
            (d / "metrics.json").write_text(json.dumps(ctl, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"[对照：{a.control}] 初始 loss {ctl['loss_first']:.4f} → 最终 {ctl['loss_last']:.4f}（{ctl['ratio_last_over_first']:.4f} 倍）")
        return
    tb.save_checkpoint(out / "ckpt.pt", model, opt, a.steps, cfg, bundle["normalizer"], bundle["stats_index"])

    # ---- 用完整的推理路径（原始观测 → 标准化 → 网络 → 还原 → 裁剪）与真实动作比较
    Z = np.concatenate([pb.load_feature_rows(table, c, chosen, ROOT / cfg["data"]["feature_dir"]) for c in cfg["data"]["cameras"]], axis=1)
    obs_raw = torch.as_tensor(np.concatenate([Z[rows], table.state[rows]], axis=1), dtype=torch.float32)
    true_a = table.action[rows]
    pred_clip = bp.predict_action(model.cpu(), bundle["normalizer"], obs_raw, clip=True).numpy()
    pred_raw = bp.predict_action(model, bundle["normalizer"], obs_raw, clip=False).numpy()
    err = pred_clip - true_a
    metrics = {
        "episodes": [int(e) for e in chosen], "n_frames": int(len(X)), "frames_per_episode": {int(e): int((ep == e).sum()) for e in chosen},
        "steps": a.steps, "lr": cfg["optim"]["lr"], "device": a.device, "seed": cfg["seed"], "seconds": round(secs, 2),
        "loss_first": hist[0]["loss"], "loss_last": hist[-1]["loss"], "loss_cont_first": hist[0]["loss_cont"], "loss_cont_last": hist[-1]["loss_cont"],
        "loss_grip_first": hist[0]["loss_grip"], "loss_grip_last": hist[-1]["loss_grip"],
        "grad_norm_first": hist[0]["grad_norm"], "grad_norm_last": hist[-1]["grad_norm"], "grad_norm_max": max(h["grad_norm"] for h in hist),
        "all_finite": bool(all(np.isfinite([h["loss"], h["grad_norm"]]).all() for h in hist)),
        "monotone_violations": int(sum(hist[i + 1]["loss"] > hist[i]["loss"] for i in range(len(hist) - 1))),
        "first_step_loss_below_half_initial": next((h["step"] for h in hist if h["loss"] < 0.5 * hist[0]["loss"]), None),
        "first_step_loss_below_tenth_initial": next((h["step"] for h in hist if h["loss"] < 0.1 * hist[0]["loss"]), None),
        "raw_units": {
            "mae_per_dim": [round(float(x), 4) for x in np.abs(err).mean(0)],
            "true_std_per_dim": [round(float(x), 4) for x in true_a.std(0)],
            "mae_over_true_std_continuous": [round(float(x), 3) for x in (np.abs(err).mean(0) / true_a.std(0))[:6]],
            "corr_continuous": [round(float(np.corrcoef(pred_clip[:, i], true_a[:, i])[0, 1]), 3) for i in range(6)],
            "gripper_sign_accuracy": round(float((np.sign(pred_clip[:, 6]) == true_a[:, 6]).mean()), 4),
            "gripper_pred_range": [round(float(pred_clip[:, 6].min()), 3), round(float(pred_clip[:, 6].max()), 3)],
            "pred_outside_unit_before_clip_fraction": [round(float((np.abs(pred_raw[:, i]) > 1).mean()), 4) for i in range(7)],
            "pred_max_abs_before_clip_per_dim": [round(float(np.abs(pred_raw[:, i]).max()), 4) for i in range(7)],
            "clip_max_change_per_dim": [round(float(np.abs(pred_raw[:, i] - pred_clip[:, i]).max()), 4) for i in range(7)],
            "true_at_saturation_0.9375_fraction": [round(float((np.isclose(np.abs(true_a[:, i]), 0.9375, atol=1e-4)).mean()), 4) for i in range(6)],
            "inverse_normalize_max_abs_diff": float((bundle["normalizer"].denorm_action(bundle["normalizer"].norm_action(torch.as_tensor(true_a, dtype=torch.float32))) - torch.as_tensor(true_a, dtype=torch.float32)).abs().max()),
        },
    }
    (out / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    (rep / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"初始 loss {metrics['loss_first']:.4f} → 最终 {metrics['loss_last']:.4f}；梯度范数 {metrics['grad_norm_first']:.3f} → {metrics['grad_norm_last']:.3f}（最大 {metrics['grad_norm_max']:.3f}）；用时 {secs:.1f}s")
    print("原始单位下 MAE（每维）：", metrics["raw_units"]["mae_per_dim"])
    print("MAE / 真实标准差（连续 6 维）：", metrics["raw_units"]["mae_over_true_std_continuous"], "；相关：", metrics["raw_units"]["corr_continuous"])
    print(f"夹爪：符号准确率 {metrics['raw_units']['gripper_sign_accuracy']:.3f}，预测取值范围 {metrics['raw_units']['gripper_pred_range']}")
    print("裁剪之前超出 [-1,1] 的比例（每维）：", metrics["raw_units"]["pred_outside_unit_before_clip_fraction"])

    # ---- 图：损失与梯度范数；预测 vs 真实动作
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    s = [h["step"] for h in hist]
    ax[0].semilogy(s, [h["loss"] for h in hist], label="total")
    ax[0].semilogy(s, [h["loss_cont"] for h in hist], label="continuous (6 dims)")
    ax[0].semilogy(s, [h["loss_grip"] for h in hist], label="gripper")
    ax[0].set_xlabel("update"); ax[0].set_ylabel("loss (standardized units)"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(s, [h["grad_norm"] for h in hist]); ax[1].set_xlabel("update"); ax[1].set_ylabel("grad norm (before clip)"); ax[1].grid(alpha=0.3)
    fig.suptitle(f"BC overfit: episodes {[int(e) for e in chosen]}, lr={cfg['optim']['lr']}")
    fig.tight_layout(); fig.savefig(rep / "loss_curve.png", dpi=110); fig.savefig(out / "loss_curve.png", dpi=110); plt.close(fig)

    fig, axs = plt.subplots(7, len(chosen), figsize=(5.2 * len(chosen), 11), sharex="col")
    axs = np.atleast_2d(axs.T).T if len(chosen) == 1 else axs
    for c, e in enumerate(chosen):
        m = ep == e
        for i in range(7):
            ax_ = axs[i, c]
            ax_.plot(fr[m], true_a[m, i], label="true", lw=1.6)
            ax_.plot(fr[m], pred_clip[m, i], "--", label="pred (clipped)", lw=1.4)
            ax_.set_ylabel(NAMES[i], fontsize=8); ax_.grid(alpha=0.3)
            if i == 6:
                ax_.set_yticks([-1, 0, 1])
        axs[0, c].set_title(f"episode {int(e)} (task {int(table.task[table.first_row[int(e)]])})"); axs[6, c].set_xlabel("frame t")
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(rep / "action_curves.png", dpi=100); fig.savefig(out / "action_curves.png", dpi=100); plt.close(fig)
    print("已写出", out, "和", rep)


if __name__ == "__main__":
    main()
