"""运行历史 BC 短训练基线，按验证误差选模并记录吞吐、显存和停止原因。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/run_bc_baseline.py

读训练和验证分区；测试分区不加载。验证集只用来"选 best"和报告，不参与训练。
输出：wm-robot-lab/outputs/bc-baseline/（best.pt、last.pt、train.csv、val.csv、resolved-config.yaml、val_batch_actions.csv）、
      learning/reports/resource-log.csv（追加一行）、learning/reports/bc-baseline/（曲线图与同样的 csv）。"""
import argparse
import csv
import json
import sys
import time
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import yaml

sys.path.insert(0, "/home/denni/Job/learning/src")
import bc_policy as bp
import data_windows as dw
import prediction_baselines as pb
import train_bc as tb

ROOT = tb.ROOT
OUT = ROOT / "wm-robot-lab/outputs/bc-baseline"
REP = ROOT / "learning/reports/bc-baseline"
RESOURCE_LOG = ROOT / "learning/reports/resource-log.csv"
LOG_FIELDS = ["date", "task", "device", "updates", "n_train_samples", "n_val_samples", "batch_size", "wall_seconds_total", "train_seconds",
              "sec_per_update", "samples_per_sec", "peak_vram_allocated_mb", "peak_vram_reserved_mb", "stopped_by", "manual_minutes", "note"]


def sync(dev):
    """在 CUDA 可用时等待设备计算完成，保证计时口径一致。"""
    if dev == "cuda":
        torch.cuda.synchronize()


def write_csv(path, rows, fields):
    """按指定字段顺序保存逐步训练与验证指标。"""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows([{k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()} for r in rows])


def raw_metrics(pred, true):
    """原始单位下的指标：连续 6 维 平均绝对误差/真实标准差、相关；夹爪符号准确率。"""
    err = np.abs(pred - true).mean(0)
    sd = true.std(0)
    return {"mae_over_std": [round(float(x), 3) for x in (err / sd)[:6]],
            "mean_mae_over_std": round(float((err / sd)[:6].mean()), 3),
            "corr": [None if pred[:, i].std() < 1e-12 else round(float(np.corrcoef(pred[:, i], true[:, i])[0, 1]), 3) for i in range(6)],   # 常数预测没有相关系数
            "gripper_sign_accuracy": round(float((np.sign(pred[:, 6]) == true[:, 6]).mean()), 4)}


def main():
    """组织本文件执行流程：运行历史 BC 短训练基线，按验证误差选模并记录吞吐、显存和停止原因。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-updates", type=int, default=500)
    ap.add_argument("--max-minutes", type=float, default=20.0)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    REP.mkdir(parents=True, exist_ok=True)

    cfg = tb.load_config()
    cfg["train"]["eval_every"] = a.eval_every
    cfg["run"] = {"max_updates": a.max_updates, "max_minutes": a.max_minutes, "device": a.device, "selection": "最低验证总损失（每隔 eval_every 次更新评估一次）",
                  "partitions": ["train", "val"]}
    (OUT / "resolved-config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    (REP / "resolved-config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    tb.set_seed(cfg["seed"])
    t_start = time.perf_counter()
    bundle = tb.build_data(cfg, partitions=("train", "val"))                  # 测试分区不加载
    D = bundle["data"]
    n_tr, n_va = len(D["train"]["X"]), len(D["val"]["X"])
    print(f"数据：训练 {n_tr} 帧（{len(set(D['train']['episode'].tolist()))} 个 episode）、验证 {n_va} 帧（{len(set(D['val']['episode'].tolist()))} 个 episode）；"
          f"batch {cfg['train']['batch_size']}，每个 epoch 约 {n_tr / cfg['train']['batch_size']:.1f} 次更新；上限 {a.max_updates} 次更新或 {a.max_minutes} 分钟；设备 {a.device}")
    train_loader = tb.make_loader(D["train"]["X"], D["train"]["Y"], cfg["train"]["batch_size"], True, cfg["seed"])
    val_loader = tb.make_loader(D["val"]["X"], D["val"]["Y"], 1024, False, cfg["seed"])
    model = tb.build_model(cfg).to(a.device)
    opt = tb.build_optimizer(cfg, model)
    if a.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    train_rows, val_rows = [], []
    ev0 = tb.evaluate(model, val_loader, cfg, a.device)
    val_rows.append({"step": 0, **{k: v for k, v in ev0.items() if k != "n"}, "is_best": 0})
    print(f"  step    0: val loss {ev0['loss']:.4f}（初始化，未训练）")
    best, best_step, train_secs, stopped_by, it = float("inf"), 0, 0.0, "max_updates", iter(train_loader)
    t_loop = time.perf_counter()
    for step in range(1, a.max_updates + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        sync(a.device)
        t0 = time.perf_counter()
        rec = tb.train_step(model, opt, batch, cfg, a.device)
        sync(a.device)
        dt = time.perf_counter() - t0
        train_secs += dt
        train_rows.append({"step": step, **rec, "seconds": dt})
        if step % a.eval_every == 0:
            ev = tb.evaluate(model, val_loader, cfg, a.device)
            is_best = ev["loss"] < best
            if is_best:
                best, best_step = ev["loss"], step
                tb.save_checkpoint(OUT / "best.pt", model, opt, step, cfg, bundle["normalizer"], bundle["stats_index"])
            val_rows.append({"step": step, **{k: v for k, v in ev.items() if k != "n"}, "is_best": int(is_best)})
            tr_recent = np.mean([r["loss"] for r in train_rows[-a.eval_every:]])
            print(f"  step {step:>4}: train loss（最近 {a.eval_every} 次平均）{tr_recent:.4f}  val loss {ev['loss']:.4f}（连续 {ev['loss_cont']:.4f}，夹爪 {ev['loss_grip']:.4f}）" + ("  ← best" if is_best else ""))
        if time.perf_counter() - t_loop >= a.max_minutes * 60:
            stopped_by = "max_minutes"
            break
    sync(a.device)
    wall_loop = time.perf_counter() - t_loop
    n_updates = len(train_rows)
    tb.save_checkpoint(OUT / "last.pt", model, opt, n_updates, cfg, bundle["normalizer"], bundle["stats_index"])
    peak_alloc = torch.cuda.max_memory_allocated() / 1e6 if a.device == "cuda" else None
    peak_res = torch.cuda.max_memory_reserved() / 1e6 if a.device == "cuda" else None
    (OUT / "best.json").write_text(json.dumps({"best_step": best_step, "best_val_loss": best, "selection": "最低验证总损失", "last_step": n_updates}, ensure_ascii=False, indent=1), encoding="utf-8")

    for d in (OUT, REP):
        write_csv(d / "train.csv", train_rows, ["step", "loss", "loss_cont", "loss_grip", "grad_norm", "seconds"])
        write_csv(d / "val.csv", val_rows, ["step", "loss", "loss_cont", "loss_grip", "is_best"])

    # ---- 重载 best，对一个真实验证 batch 输出动作；并在整个验证集上用原始单位评估 best 与 last
    table = dw.load_table()
    used = sorted(set(D["train"]["episode"].tolist()) | set(D["val"]["episode"].tolist()))
    Z = np.concatenate([pb.load_feature_rows(table, c, used, ROOT / cfg["data"]["feature_dir"]) for c in cfg["data"]["cameras"]], axis=1)
    vrows = D["val"]["rows"]
    obs_raw_all = torch.as_tensor(np.concatenate([Z[vrows], table.state[vrows]], axis=1), dtype=torch.float32)
    true_all = table.action[vrows]
    res = {}
    for name in ("best", "last"):
        m, _, norm, step, ck = tb.load_checkpoint(OUT / f"{name}.pt", "cpu")
        pred = bp.predict_action(m, norm, obs_raw_all).numpy()
        res[name] = {"step": step, **raw_metrics(pred, true_all)}
        if name == "best":
            first = np.arange(256)                                           # 一个真实的验证 batch：验证集的前 256 帧
            rows_out = []
            for i in first:
                r = {"episode": int(D["val"]["episode"][i]), "frame": int(D["val"]["frame"][i])}
                r |= {f"true_a{j}": float(true_all[i, j]) for j in range(7)} | {f"pred_a{j}": float(pred[i, j]) for j in range(7)}
                rows_out.append(r)
            fields = list(rows_out[0])
            for d in (OUT, REP):
                write_csv(d / "val_batch_actions.csv", rows_out, fields)
            print(f"重载 best（step {step}）：对验证集前 256 帧输出动作，预测全部有限：{bool(np.isfinite(pred[:256]).all())}")
    # 参照：不看观测、永远预测训练集均值动作
    tr_a = table.action[D["train"]["rows"]]
    mean_pred = np.tile(tr_a.mean(0), (len(true_all), 1))
    res["predict_train_mean"] = raw_metrics(mean_pred, true_all) | {"note": "夹爪符号准确率用训练集夹爪均值的符号"}
    # 参照的损失（标准化单位）：连续维预测 0（训练均值），夹爪预测训练均值
    Yv = D["val"]["Y"]
    g_mean = float(D["train"]["Y"][:, 6].mean())
    base_loss = {"loss_cont": float((Yv[:, :6] ** 2).mean()), "loss_grip": float(((Yv[:, 6] - g_mean) ** 2).mean())}
    base_loss["loss"] = base_loss["loss_cont"] + cfg["loss"]["grip_weight"] * base_loss["loss_grip"]

    best_row = next(r for r in val_rows if r["step"] == best_step)
    summary = {"updates": n_updates, "stopped_by": stopped_by, "best_step": best_step, "best_val_loss": best, "last_val_loss": val_rows[-1]["loss"],
               "init_val_loss": ev0["loss"], "predict_train_mean_val_loss": base_loss, "n_train_samples": n_tr, "n_val_samples": n_va,
               "train_episodes": len(set(D["train"]["episode"].tolist())), "val_episodes": len(set(D["val"]["episode"].tolist())),
               "wall_seconds_total": round(time.perf_counter() - t_start, 2), "loop_seconds": round(wall_loop, 2), "train_seconds": round(train_secs, 3),
               "sec_per_update": round(train_secs / n_updates, 5), "samples_per_sec": round(n_updates * cfg["train"]["batch_size"] / train_secs, 1),
               "peak_vram_allocated_mb": None if peak_alloc is None else round(peak_alloc, 1), "peak_vram_reserved_mb": None if peak_res is None else round(peak_res, 1),
               "device": a.device, "raw_units_on_val": res, "best_val_row": best_row}
    for d in (OUT, REP):
        (d / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"best：step {best_step}，val loss {best:.4f}；last：step {n_updates}，val loss {val_rows[-1]['loss']:.4f}；初始化 {ev0['loss']:.4f}；永远预测训练均值 {base_loss['loss']:.4f}")
    print(f"用时：训练 {train_secs:.2f}s（{train_secs / n_updates * 1000:.2f} ms/次更新，{summary['samples_per_sec']:.0f} 样本/秒），含评估循环 {wall_loop:.1f}s，含数据读取总计 {summary['wall_seconds_total']:.1f}s；峰值显存 {peak_alloc}")
    for name in ("best", "last", "predict_train_mean"):
        print(f"  验证集（原始单位）{name}：MAE/标准差 {res[name]['mean_mae_over_std']}，相关 {res[name]['corr']}，夹爪符号准确率 {res[name]['gripper_sign_accuracy']}")

    # ---- 资源日志（追加）
    new = not RESOURCE_LOG.exists()
    with open(RESOURCE_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS, lineterminator="\n")
        if new:
            w.writeheader()
        w.writerow({"date": str(date.today()), "task": "d3-h4 BC 短训练", "device": a.device, "updates": n_updates, "n_train_samples": n_tr, "n_val_samples": n_va,
                    "batch_size": cfg["train"]["batch_size"], "wall_seconds_total": summary["wall_seconds_total"], "train_seconds": summary["train_seconds"],
                    "sec_per_update": summary["sec_per_update"], "samples_per_sec": summary["samples_per_sec"], "peak_vram_allocated_mb": summary["peak_vram_allocated_mb"],
                    "peak_vram_reserved_mb": summary["peak_vram_reserved_mb"], "stopped_by": stopped_by, "manual_minutes": "",
                    "note": "wall 为墙钟时间（含读数据与评估）；人工耗时没有计时，留空；显存为 PyTorch 分配器口径，不含 CUDA 上下文"})

    # ---- 曲线
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    tr = np.array([r["loss"] for r in train_rows])
    k = a.eval_every
    ax[0].plot(range(1, n_updates + 1), tr, alpha=0.35, label="train (every update)")
    ax[0].plot(range(k, n_updates + 1, k), [np.mean(tr[i - k:i]) for i in range(k, n_updates + 1, k)], "o-", label=f"train (mean of {k})")
    ax[0].plot([r["step"] for r in val_rows], [r["loss"] for r in val_rows], "s-", label="val")
    ax[0].axhline(base_loss["loss"], color="gray", ls=":", label="always predict train mean (val)")
    ax[0].axvline(best_step, color="green", ls="--", alpha=0.6, label=f"best (step {best_step})")
    ax[0].set_xlabel("update"); ax[0].set_ylabel("loss (standardized units)"); ax[0].set_yscale("log"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
    ax[1].plot([r["step"] for r in val_rows], [r["loss_cont"] for r in val_rows], "s-", label="val continuous (6 dims)")
    ax[1].plot([r["step"] for r in val_rows], [r["loss_grip"] for r in val_rows], "^-", label="val gripper")
    ax[1].set_xlabel("update"); ax[1].set_ylabel("val loss terms"); ax[1].legend(); ax[1].grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(REP / "curves.png", dpi=110); fig.savefig(OUT / "curves.png", dpi=110); plt.close(fig)
    print("已写出", OUT, "、", REP, "和", RESOURCE_LOG)


if __name__ == "__main__":
    main()
