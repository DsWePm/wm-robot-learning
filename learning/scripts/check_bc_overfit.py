"""d3-h3 核对：BC 过拟合实验的产物与结论是否站得住。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python /home/denni/Job/learning/scripts/check_bc_overfit.py

检查内容（对应路线图 d3-h3 的"检查"，另加几项）：
  A. 产物齐全、损失曲线有限且明显下降、与 metrics.json 一致；
  B. 样本：选取规则、都在训练分区、帧数与表一致、只加载训练分区；
  C. 可复现：从头重跑前 30 步，损失与记录一致；
  D. checkpoint：能重载，重载后重新预测，与记录的指标一致；
  E. 动作单位：反标准化(标准化(a)) ≈ a；夹爪原样（均值 0、尺度 1）、标签只有 ±1、−1 对应更大的开度（是开关不是关节角）；裁剪只在 [-1,1]；
  F. 对照实验的记录与报告里写的一致；报告里写明了"训练拟合 ≠ 闭环成功率"。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
import bc_policy as bp
import data_windows as dw
import prediction_baselines as pb
import train_bc as tb

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/home/denni/Job/wm-robot-lab/outputs/bc-overfit")
ap.add_argument("--rep", default="/home/denni/Job/learning/reports/bc-overfit")
ap.add_argument("--report", default="/home/denni/Job/learning/reports/bc-overfit.md")
ap.add_argument("--script", default="/home/denni/Job/learning/scripts/run_bc_overfit.py")
args = ap.parse_args()
OUT, REP = Path(args.out), Path(args.rep)
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  —  {detail}" if detail else ""))


def read_loss(path):
    with open(path, encoding="utf-8") as f:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(f)]


cfg = tb.load_config()
table = dw.load_table()
m = json.loads((REP / "metrics.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- A. 产物与损失曲线
print("== A. 产物与损失曲线")
need = [OUT / "ckpt.pt", OUT / "loss.csv", OUT / "metrics.json", REP / "loss.csv", REP / "metrics.json", REP / "loss_curve.png", REP / "action_curves.png"]
check("产物齐全：loss.csv、metrics.json、checkpoint、两张图", all(p.exists() for p in need), str([p.name for p in need if not p.exists()]))
check("两张图不是空文件（>5KB）", all((REP / n).exists() and (REP / n).stat().st_size > 5000 for n in ("loss_curve.png", "action_curves.png")))
hist = read_loss(REP / "loss.csv")
loss = np.array([h["loss"] for h in hist])
check(f"loss.csv 共 {m['steps']} 行、步数 1..{m['steps']}，全部有限", len(hist) == m["steps"] == 200 and [int(h["step"]) for h in hist] == list(range(1, 201)) and np.isfinite(loss).all() and np.isfinite([h["grad_norm"] for h in hist]).all())
check("损失明显下降：最终 < 初始的 5%（路线图：能下降，或给出不下降的原因）", loss[-1] < 0.05 * loss[0], f"{loss[0]:.4f} → {loss[-1]:.4f}")
check("metrics.json 与 loss.csv 一致", np.isclose(m["loss_first"], loss[0], rtol=1e-4) and np.isclose(m["loss_last"], loss[-1], rtol=1e-3) and m["monotone_violations"] == int((np.diff(loss) > 0).sum()))
check("两份 loss.csv（outputs 与 reports）内容相同", (OUT / "loss.csv").read_bytes() == (REP / "loss.csv").read_bytes())
check("总损失 = 连续项 + grip_weight × 夹爪项（逐步）", all(abs(h["loss"] - (h["loss_cont"] + cfg["loss"]["grip_weight"] * h["loss_grip"])) < 1e-4 * max(1, h["loss"]) for h in hist))
print(f"  （信息）损失在第 {m['first_step_loss_below_half_initial']} 步降到初始的一半以下，第 {m['first_step_loss_below_tenth_initial']} 步降到十分之一以下；梯度范数 {m['grad_norm_first']:.3f} → {m['grad_norm_last']:.3f}；200 步时曲线仍在下降（没有走平）")

# ---------------------------------------------------------------- B. 样本
print("\n== B. 样本")
splits = json.loads((tb.ROOT / cfg["data"]["splits"]).read_text(encoding="utf-8"))
parts = {k: sorted(e for t in splits["tasks"].values() for e in t[k]) for k in ("train", "val", "test")}
chosen = m["episodes"]
rule = [min(e for e in parts["train"] if int(table.task[table.first_row[e]]) == t) for t in (34, 38)]
check("选取规则：每个任务编号最小的训练 episode", chosen == rule, f"{chosen}")
check("样本都在训练分区，不在验证、测试分区", all(e in parts["train"] for e in chosen) and not (set(chosen) & set(parts["val"]) | set(chosen) & set(parts["test"])))
check("帧数与表一致，样本总数 = 各 episode 帧数之和", all(m["frames_per_episode"][str(e)] == table.length[e] for e in chosen) and m["n_frames"] == sum(table.length[e] for e in chosen), str(m["frames_per_episode"]))
bundle = tb.build_data(cfg, partitions=("train",))
check("只加载了训练分区（数据字典里只有 train；X 里没有验证、测试 episode）", set(bundle["data"]) == {"train"} and not (set(bundle["data"]["train"]["episode"].tolist()) & (set(parts["val"]) | set(parts["test"]))))
src = Path(args.script).read_text(encoding="utf-8")
check("实验脚本里加载数据时写的是 partitions=(\"train\",)，没有用验证集", 'partitions=("train",)' in src and "val_loader" not in src)

# ---------------------------------------------------------------- C. 可复现
print("\n== C. 可复现")
tb.set_seed(cfg["seed"])
D = bundle["data"]["train"]
mask = np.isin(D["episode"], chosen)
X, Y = D["X"][mask], D["Y"][mask]
model = tb.build_model(cfg)
opt = tb.build_optimizer(cfg, model)
h2 = tb.train_loop(model, opt, [(X, Y)], cfg, "cpu", 30, log=None)
check("从头重跑前 30 步，损失与 loss.csv 完全一致（相对差 < 1e-5）", all(abs(a["loss"] - b["loss"]) < 1e-5 * max(1, b["loss"]) for a, b in zip(h2, hist[:30])),
      f"第 30 步 {h2[-1]['loss']:.6f} vs {hist[29]['loss']:.6f}")
check("梯度范数也一致", all(abs(a["grad_norm"] - b["grad_norm"]) < 1e-4 * max(1, b["grad_norm"]) for a, b in zip(h2, hist[:30])))

# ---------------------------------------------------------------- D. checkpoint
print("\n== D. checkpoint 与指标")
model_l, opt_l, norm, step, ck = tb.load_checkpoint(OUT / "ckpt.pt", "cpu")
check("checkpoint 可重载，step=200，配置里学习率与记录一致", step == m["steps"] and ck["config"]["optim"]["lr"] == m["lr"])
rows = D["rows"][mask]
Z = np.concatenate([pb.load_feature_rows(table, c, chosen, tb.ROOT / cfg["data"]["feature_dir"]) for c in cfg["data"]["cameras"]], axis=1)
obs_raw = torch.as_tensor(np.concatenate([Z[rows], table.state[rows]], axis=1), dtype=torch.float32)
true_a = table.action[rows]
pred = bp.predict_action(model_l, norm, obs_raw, clip=True).numpy()
mae = np.abs(pred - true_a).mean(0)
check("重载后重新预测：每维平均绝对误差与记录一致（相差 < 1e-3）", np.allclose(mae, m["raw_units"]["mae_per_dim"], atol=1e-3), f"{np.round(mae, 4).tolist()}")
check("预测与真实动作：连续 6 维相关 > 0.99", all(np.corrcoef(pred[:, i], true_a[:, i])[0, 1] > 0.99 for i in range(6)))

# ---------------------------------------------------------------- E. 动作单位
print("\n== E. 动作单位、夹爪、裁剪")
a_t = torch.as_tensor(true_a, dtype=torch.float32)
check("反标准化(标准化(a)) ≈ a（最大差 < 1e-5）", (norm.denorm_action(norm.norm_action(a_t)) - a_t).abs().max().item() < 1e-5)
stats = json.loads((tb.ROOT / cfg["data"]["train_stats"]).read_text(encoding="utf-8"))
manual = (a_t[:, :6].numpy() - np.array(stats["action"]["mean"][:6])) / (np.array(stats["action"]["std"][:6]) + cfg["data"]["eps"])
check("连续 6 维的标准化标签 = (a − 训练均值)/(训练标准差+eps)，与 train_stats.json 手算一致", np.allclose(Y[:, :6].numpy(), manual, atol=1e-4))
check("夹爪：标准化是恒等（均值 0、尺度 1），标签只有 ±1 —— 当作开关，不当关节角", norm.act_mean[6].item() == 0 and norm.act_scale[6].item() == 1 and set(np.unique(true_a[:, 6]).tolist()) == {-1.0, 1.0} and torch.equal(Y[:, 6], a_t[:, 6]))
width = table.state[rows, 6] - table.state[rows, 7]
check("−1 对应更大的指间开度（−1=张开，+1=闭合；与 d2-h2 审计一致）", width[true_a[:, 6] == -1].mean() > width[true_a[:, 6] == 1].mean(), f"{width[true_a[:, 6] == -1].mean():.4f} vs {width[true_a[:, 6] == 1].mean():.4f}")
check("夹爪符号准确率 ≥ 99%", (np.sign(pred[:, 6]) == true_a[:, 6]).mean() >= 0.99, f"{(np.sign(pred[:, 6]) == true_a[:, 6]).mean():.3f}")
check("裁剪后全部预测在 [-1, 1] 内", np.abs(pred).max() <= 1.0)
raw_pred = bp.predict_action(model_l, norm, obs_raw, clip=False).numpy()
check("裁剪只改动了夹爪那一维（连续 6 维裁剪前就在 [-1,1] 内）", np.abs(raw_pred[:, :6]).max() <= 1.0 and np.abs(raw_pred - pred).max() == np.abs(raw_pred[:, 6] - pred[:, 6]).max())
print(f"  （信息）裁剪前夹爪最大绝对值 {np.abs(raw_pred[:, 6]).max():.4f}，裁剪造成的最大改动 {np.abs(raw_pred - pred).max():.4f}；数据里 a0、a2 在 ±0.9375 处有平台，裁剪范围 [-1,1] 不会限制到 0.9375")

# ---------------------------------------------------------------- F. 对照与报告
print("\n== F. 对照实验与报告")
ctl = {c: json.loads((REP / f"control-{c}" / "metrics.json").read_text(encoding="utf-8")) for c in ("shift", "shuffle") if (REP / f"control-{c}" / "metrics.json").exists()}
check("两个对照实验的记录都在（标签错位一帧、标签随机打乱）", set(ctl) == {"shift", "shuffle"})
check("对照：标签错位一帧同样能过拟合（最终/初始 < 5%）——说明过拟合测试抓不到这类错误", ctl.get("shift", {}).get("ratio_last_over_first", 1) < 0.05, f"{ctl.get('shift', {}).get('ratio_last_over_first')}")
check("对照：随机标签 200 步内也明显下降，但比正确标签慢（损失高出 5 倍以上）", 0 < ctl.get("shuffle", {}).get("loss_last", 0) and ctl["shuffle"]["loss_last"] > 5 * m["loss_last"] and ctl["shuffle"]["ratio_last_over_first"] < 0.2)
report = Path(args.report).read_text(encoding="utf-8")
check("报告写明：不是任务成功／没有闭环成功率／过拟合抓不到标签错位", all(s in report for s in ("闭环成功率", "不登记为任务成功", "抓不到标签错位", "标签错位一帧")))
check("报告里的数字与 metrics.json 一致（初始/最终损失、样本 ID）", "2.1488" in report and "0.0031" in report and "1273" in report and "1283" in report and "220" in report)

n_fail = results.count(False)
print(f"\n== 汇总：{len(results) - n_fail}/{len(results)} 项通过" + ("" if not n_fail else f"，{n_fail} 项失败"))
sys.exit(1 if n_fail else 0)
