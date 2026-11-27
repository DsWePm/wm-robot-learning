"""检查历史 BC 短训练产物、验证集选模、训练上限和结果记录。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python /home/denni/Job/learning/scripts/check_bc_baseline.py

检查内容（对应路线图 d3-h4 的"检查"）：
  A. 产物齐全、损失有限、与汇总一致；
  B. 训练与验证样本分开（episode 无交集、样本数与表一致、测试分区未加载）；
  C. best 的选择依据明确：只按验证损失、每隔固定次数评估、最小者；last 是最后一步；
  D. 两个 checkpoint 都能重载，预测有限，归一化参数一致；用重载的模型重算验证损失与记录一致；
  E. 真实验证 batch 的动作输出：来自验证分区、与表中真实动作对得上、在 [-1,1] 内；
  F. 资源记录：步数、样本数、耗时、峰值显存，不超过 6GB 软上限；
  G. 报告写明了关键的限定（验证集只用于选 best、没有测试、不代表闭环成功率、best 的选择有噪声）。"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, "/home/denni/Job/learning/src")
import bc_policy as bp
import data_windows as dw
import prediction_baselines as pb
import train_bc as tb

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/home/denni/Job/wm-robot-lab/outputs/bc-baseline")
ap.add_argument("--rep", default="/home/denni/Job/learning/reports/bc-baseline")
ap.add_argument("--log", default="/home/denni/Job/learning/reports/resource-log.csv")
ap.add_argument("--report", default="/home/denni/Job/learning/reports/bc-baseline.md")
ap.add_argument("--script", default="/home/denni/Job/learning/scripts/run_bc_baseline.py")
args = ap.parse_args()
OUT, REP = Path(args.out), Path(args.rep)
results = []


def check(name, ok, detail=""):
    """检查给定条件并记录结果；失败时保留诊断提示。"""
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  —  {detail}" if detail else ""))


def read_csv(p):
    """读取训练曲线并转换数值字段，空字段保留为空值。"""
    with open(p, encoding="utf-8") as f:
        return [{k: (float(v) if v not in ("",) else None) for k, v in r.items()} for r in csv.DictReader(f)]


cfg = tb.load_config()
table = dw.load_table()
S = json.loads((REP / "summary.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- A. 产物
print("== A. 产物与损失")
need = [OUT / n for n in ("best.pt", "last.pt", "train.csv", "val.csv", "resolved-config.yaml", "best.json", "val_batch_actions.csv", "summary.json")] + [REP / "curves.png", REP / "summary.json"]
check("产物齐全：best/last checkpoint、train.csv、val.csv、resolved-config.yaml、验证 batch 动作、曲线图", all(p.exists() for p in need), str([p.name for p in need if not p.exists()]))
rc = yaml.safe_load((OUT / "resolved-config.yaml").read_text(encoding="utf-8"))
check("resolved-config.yaml 记录了实际生效的配置（种子、学习率、batch、上限、选择规则）", rc["seed"] == cfg["seed"] and rc["optim"]["lr"] == cfg["optim"]["lr"] and rc["train"]["batch_size"] == cfg["train"]["batch_size"]
      and rc["run"]["max_updates"] == 500 and rc["run"]["max_minutes"] == 20 and "验证" in rc["run"]["selection"], str(rc["run"]))
tr = read_csv(OUT / "train.csv")
va = read_csv(OUT / "val.csv")
check("train.csv 共 500 行、步数 1..500，损失与梯度范数全部有限", len(tr) == 500 and [int(r["step"]) for r in tr] == list(range(1, 501)) and np.isfinite([[r["loss"], r["grad_norm"]] for r in tr]).all())
check("val.csv：第 0、50、…、500 步共 11 行，损失全部有限", [int(r["step"]) for r in va] == list(range(0, 501, 50)) and np.isfinite([r["loss"] for r in va]).all())
check("总损失 = 连续项 + grip_weight × 夹爪项（逐行）", all(abs(r["loss"] - (r["loss_cont"] + cfg["loss"]["grip_weight"] * r["loss_grip"])) < 1e-4 * max(1, r["loss"]) for r in tr + va))
check("两处 train.csv／val.csv（outputs 与 reports）内容相同", all((OUT / n).read_bytes() == (REP / n).read_bytes() for n in ("train.csv", "val.csv")))
check("验证损失明显下降：最小的验证损失 < 初始化时的 50%", min(r["loss"] for r in va[1:]) < 0.5 * va[0]["loss"], f"{va[0]['loss']:.4f} → {min(r['loss'] for r in va[1:]):.4f}")

# ---------------------------------------------------------------- B. 训练与验证分开
print("\n== B. 训练与验证样本分开")
splits = json.loads((tb.ROOT / cfg["data"]["splits"]).read_text(encoding="utf-8"))
parts = {k: sorted(e for t in splits["tasks"].values() for e in t[k]) for k in ("train", "val", "test")}
check("训练、验证、测试 episode 两两无交集", not (set(parts["train"]) & set(parts["val"])) and not (set(parts["train"]) & set(parts["test"])) and not (set(parts["val"]) & set(parts["test"])))
n_tr, n_va = sum(table.length[e] for e in parts["train"]), sum(table.length[e] for e in parts["val"])
check(f"样本数：训练 {n_tr}（63 个 episode）、验证 {n_va}（14 个 episode）与表一致，且与记录一致", S["n_train_samples"] == n_tr and S["n_val_samples"] == n_va and S["train_episodes"] == 63 and S["val_episodes"] == 14)
bundle = tb.build_data(cfg, partitions=("train", "val"))
check("只加载训练和验证分区；验证样本里没有训练或测试 episode", set(bundle["data"]) == {"train", "val"}
      and not (set(bundle["data"]["val"]["episode"].tolist()) & (set(parts["train"]) | set(parts["test"]))) and not (set(bundle["data"]["train"]["episode"].tolist()) & (set(parts["val"]) | set(parts["test"]))))
src = Path(args.script).read_text(encoding="utf-8")
check("脚本里加载数据时写的是 partitions=(\"train\", \"val\")，源码里没有出现测试分区", 'partitions=("train", "val")' in src and '"test"' not in src)

# ---------------------------------------------------------------- C. best 的选择依据
print("\n== C. best 的选择依据")
evals = [r for r in va if r["step"] > 0]
arg = min(evals, key=lambda r: r["loss"])
bj = json.loads((OUT / "best.json").read_text(encoding="utf-8"))
check("best 的步数 = 验证损失最小的那次评估（不含第 0 步）", int(arg["step"]) == bj["best_step"] == S["best_step"], f"step {bj['best_step']}，val loss {arg['loss']:.4f}")
run_min, flags = float("inf"), []
for r in evals:
    flags.append(int(r["loss"] < run_min))
    run_min = min(run_min, r["loss"])
check("val.csv 的 is_best 标记 = 严格刷新历史最小值", flags == [int(r["is_best"]) for r in evals])
mb, bb, nb, sb, ckb = tb.load_checkpoint(OUT / "best.pt", "cpu")
ml, bl, nl, sl, ckl = tb.load_checkpoint(OUT / "last.pt", "cpu")
check("best.pt 的 step = best 步数；last.pt 的 step = 500（最后一次更新）", sb == bj["best_step"] and sl == 500, f"{sb}, {sl}")
check("selection 的依据写在配置里：最低验证总损失；测试分区不参与选择", "验证" in ckb["config"]["run"]["selection"] and "test" not in ckb["config"]["run"]["partitions"])

# ---------------------------------------------------------------- D. checkpoint 重载
print("\n== D. checkpoint 重载与一致性")
check("两个 checkpoint 的归一化参数完全一致，且与当前由训练统计重建的一致", all(torch.equal(nb.state_dict()[k], nl.state_dict()[k]) and torch.allclose(nb.state_dict()[k], bundle["normalizer"].state_dict()[k], atol=1e-5) for k in nb.state_dict()))
check("统计索引一致（训练 episode 摘要、train_stats 文件哈希、相机）", ckb["stats_index"] == ckl["stats_index"] == bundle["stats_index"])
check("配置一致（学习率、种子、hidden）", ckb["config"]["optim"] == ckl["config"]["optim"] and ckb["config"]["seed"] == ckl["config"]["seed"] and ckb["config"]["model"] == ckl["config"]["model"])
vl = tb.make_loader(bundle["data"]["val"]["X"], bundle["data"]["val"]["Y"], 1024, False, cfg["seed"])
eb, el = tb.evaluate(mb, vl, cfg, "cpu"), tb.evaluate(ml, vl, cfg, "cpu")
check("重载 best 重算验证损失，与 val.csv 里记录的一致（相差 < 1e-3；训练在 GPU、这里在 CPU）", abs(eb["loss"] - arg["loss"]) < 1e-3, f"{eb['loss']:.5f} vs {arg['loss']:.5f}")
check("重载 last 重算验证损失，与 val.csv 里第 500 步一致", abs(el["loss"] - va[-1]["loss"]) < 1e-3, f"{el['loss']:.5f} vs {va[-1]['loss']:.5f}")
vx = bundle["data"]["val"]["X"]
with torch.no_grad():
    check("两个模型对整个验证集的输出都是有限数，形状 (N, 7)", torch.isfinite(mb(vx)).all() and torch.isfinite(ml(vx)).all() and tuple(mb(vx).shape) == (n_va, 7))

# ---------------------------------------------------------------- E. 真实验证 batch 的动作
print("\n== E. 真实验证 batch 的动作输出")
acts = pd.read_csv(OUT / "val_batch_actions.csv")
check("共 256 行，来自验证分区，没有训练或测试 episode", len(acts) == 256 and set(acts.episode.unique()) <= set(parts["val"]))
check("预测全部有限，且在 [-1, 1] 内", np.isfinite(acts[[f"pred_a{j}" for j in range(7)]].to_numpy()).all() and acts[[f"pred_a{j}" for j in range(7)]].abs().to_numpy().max() <= 1.0)
raw = pd.concat([pd.read_parquet(p) for p in sorted((dw.DATA_DIR / "data").rglob("*.parquet"))], ignore_index=True)
ok_true = True
for i in (0, 100, 255):
    e, t = int(acts.episode[i]), int(acts.frame[i])
    a = np.asarray(raw[(raw.episode_index == e) & (raw.frame_index == t)].iloc[0]["action"], float)
    ok_true &= np.allclose(a, acts[[f"true_a{j}" for j in range(7)]].iloc[i].to_numpy(), atol=1e-5)
check("手查 3 行：表里的真实动作与输出文件里的 true_a 一致", ok_true)
Z = np.concatenate([pb.load_feature_rows(table, c, sorted(set(parts["train"]) | set(parts["val"])), tb.ROOT / cfg["data"]["feature_dir"]) for c in cfg["data"]["cameras"]], axis=1)
vrows = bundle["data"]["val"]["rows"][:256]
obs = torch.as_tensor(np.concatenate([Z[vrows], table.state[vrows]], axis=1), dtype=torch.float32)
again = bp.predict_action(mb, nb, obs).numpy()
check("重载 best 重新预测，与输出文件里的 pred_a 一致（最大差 < 1e-4）", np.abs(again - acts[[f"pred_a{j}" for j in range(7)]].to_numpy()).max() < 1e-4)

# ---------------------------------------------------------------- F. 资源
print("\n== F. 资源记录")
log = pd.read_csv(args.log)
row = log[log.task.str.contains("d3-h4")].iloc[-1]
check("resource-log.csv 有本次记录：步数 500、样本 6758／1571、batch 256", int(row.updates) == 500 and int(row.n_train_samples) == 6758 and int(row.n_val_samples) == 1571 and int(row.batch_size) == 256)
check("秒/更新 = 训练耗时 ÷ 更新次数（只算训练步，不含评估与读数据）", abs(row.sec_per_update - row.train_seconds / 500) < 1e-4, f"{row.sec_per_update:.5f}")
check("墙钟总耗时不超过 20 分钟上限；停止原因是 max_updates", row.wall_seconds_total < 20 * 60 and row.stopped_by == "max_updates", f"{row.wall_seconds_total:.1f}s")
check("峰值显存远低于 6GB 软上限（PyTorch 分配器口径）", row.peak_vram_allocated_mb < 6000, f"{row.peak_vram_allocated_mb} MB（reserved {row.peak_vram_reserved_mb} MB）")
check("日志里人工耗时留空（没有计时），并有口径说明", pd.isna(row.manual_minutes) and "人工耗时没有计时" in row.note)
check("汇总与日志一致", S["updates"] == 500 and abs(S["train_seconds"] - row.train_seconds) < 1e-3)

# ---------------------------------------------------------------- G. 报告
print("\n== G. 报告")
rep = Path(args.report).read_text(encoding="utf-8")
check("报告写明限定：验证集只用于选 best／没有测试分区／不代表闭环成功率／best 的选择有噪声", all(s in rep for s in ("只用来选 best", "没有使用测试", "闭环成功率", "有噪声")))
check("报告里的关键数字与汇总一致（best 步数、验证损失、基线、耗时、显存）", all(s in rep for s in (str(S["best_step"]), f"{S['best_val_loss']:.4f}", "2.0235", "25.6", "6758", "1571")))
print(f"  （信息）训练损失（最近 50 次平均）最后为 {np.mean([r['loss'] for r in tr[-50:]]):.4f}，验证损失 {va[-1]['loss']:.4f}：训练与验证之间有明显差距，验证损失从第 150 步附近基本走平")

n_fail = results.count(False)
print(f"\n== 汇总：{len(results) - n_fail}/{len(results)} 项通过" + ("" if not n_fail else f"，{n_fail} 项失败"))
sys.exit(1 if n_fail else 0)
