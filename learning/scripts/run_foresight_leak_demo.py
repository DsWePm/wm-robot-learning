"""复现不同前瞻来源导致的验证与部署差异，作为历史数据泄露诊断。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/run_foresight_leak_demo.py

这是一个教学性的诊断实验（单种子、训练步数同 d3-h4），不是研究结论。输出：learning/reports/foresight-leak-demo.json 与 .csv。

前瞻的来源（x 为当前的 (z_t, s_t)，目标是当前动作 a_t，转移 = 同一 episode 里的相邻两帧）：
  base            不给前瞻（就是 d3-h4 的 BC，但样本限定为"有下一帧"的转移）
  oracle_all      真实的下一帧 (z_{t+1}, s_{t+1})   —— 部署时拿不到，有泄漏
  oracle_s        只给真实的下一帧状态 s_{t+1}
  oracle_z        只给真实的下一帧视觉特征 z_{t+1}
  leaky_wm        线性动作条件 WM（d2-h6 的岭回归）用**真实动作**预测的下一帧 —— 看起来像"WM 的预测"，其实带着动作信息
  honest_wm       线性**无动作** WM 预测的下一帧 —— 部署时拿得到，没有泄漏
  shuffled        honest_wm 的前瞻在样本间随机打乱 —— 对照：策略有没有真的用前瞻
评估两次：val_same = 验证集的前瞻与训练时同样的方式构造；val_deploy = 部署时能拿到的前瞻（诚实的 WM 预测）。"""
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

OUT = Path("/home/denni/Job/learning/reports")
UPDATES, BATCH, SEED = 500, 256, 7
LAM = {"act": (1000.0, 100.0), "noact": (1000.0, 1000.0)}          # d2-h6 里交叉验证选出的 λ（latent、state）


def main():
    """组织本文件执行流程：复现不同前瞻来源导致的验证与部署差异，作为历史数据泄露诊断。"""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = tb.load_config()
    tb.set_seed(SEED)
    table = dw.load_table()
    bundle = tb.build_data(cfg, partitions=("train", "val"))
    parts, norm = bundle["parts"], bundle["normalizer"]
    used = parts["train"] + parts["val"]
    z_rows = pb.load_feature_rows(table, "image", used, tb.ROOT / cfg["data"]["feature_dir"])
    T = {"train": pb.build_transitions(table, z_rows, parts["train"]), "val": pb.build_transitions(table, z_rows, parts["val"])}
    sc = pb.fit_scales(table, z_rows, parts["train"], T["train"])
    wm_act = pb.LinearResidual(*LAM["act"], True).fit(T["train"], sc)
    wm_noact = pb.LinearResidual(*LAM["noact"], False).fit(T["train"], sc)
    print(f"转移：训练 {len(T['train'])}、验证 {len(T['val'])}；线性 WM（d2-h6）：动作条件 λ={LAM['act']}，无动作 λ={LAM['noact']}")

    def obs(z, s):
        """将指定视觉与机械臂状态拼接并按历史训练统计标准化。"""
        return norm.norm_obs(torch.as_tensor(np.concatenate([z, s], axis=1), dtype=torch.float32))

    data = {}
    for part, t in T.items():
        zn, sn = wm_noact.predict(t)
        za, sa = wm_act.predict(t)
        data[part] = {"X": obs(t.z, t.s), "Y": norm.norm_action(torch.as_tensor(t.a, dtype=torch.float32)),
                      "true": obs(t.z_next, t.s_next), "honest": obs(zn, sn), "leaky": obs(za, sa)}
    perm = {p: torch.as_tensor(np.random.default_rng(0).permutation(len(data[p]["X"]))) for p in data}
    Z, S = slice(0, 512), slice(512, 520)
    variants = {   # 名称: (训练/same 用的前瞻, 部署时用的前瞻)
        "base": (None, None),
        "oracle_all": (lambda d, p: d["true"], lambda d, p: d["honest"]),
        "oracle_s": (lambda d, p: d["true"][:, S], lambda d, p: d["honest"][:, S]),
        "oracle_z": (lambda d, p: d["true"][:, Z], lambda d, p: d["honest"][:, Z]),
        "leaky_wm": (lambda d, p: d["leaky"], lambda d, p: d["honest"]),
        "honest_wm": (lambda d, p: d["honest"], lambda d, p: d["honest"]),
        "shuffled": (lambda d, p: d["honest"][perm[p]], lambda d, p: d["honest"][perm[p]]),
    }

    def build(part, fore):
        """为某一分区组装当前观测及指定来源的前瞻，保持对照接口一致。"""
        d = data[part]
        return d["X"] if fore is None else torch.cat([d["X"], fore(d, part)], dim=1)

    results = []
    for name, (f_same, f_dep) in variants.items():
        Xtr, Xva_same = build("train", f_same), build("val", f_same)
        Xva_dep = build("val", f_dep)
        tb.set_seed(SEED)
        model = bp.BCPolicy(Xtr.shape[1], cfg["model"]["hidden"], cfg["model"]["n_hidden_layers"]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"])
        loader = tb.make_loader(Xtr, data["train"]["Y"], BATCH, True, SEED)
        tb.train_loop(model, opt, loader, cfg, dev, UPDATES, log=None)
        ev = lambda X: tb.evaluate(model, tb.make_loader(X, data["val"]["Y"], 1024, False, SEED), cfg, dev)
        tr = tb.evaluate(model, tb.make_loader(Xtr, data["train"]["Y"], 1024, False, SEED), cfg, dev)       # 训练集上的损失（评估模式）
        same, dep = ev(Xva_same), ev(Xva_dep)
        results.append({"variant": name, "input_dim": int(Xtr.shape[1]), "train_loss": tr["loss"], "val_same": same["loss"], "val_deploy": dep["loss"],
                        "val_same_cont": same["loss_cont"], "val_deploy_cont": dep["loss_cont"], "val_same_grip": same["loss_grip"], "val_deploy_grip": dep["loss_grip"]})
        print(f"  {name:11s} 输入 {Xtr.shape[1]:>4} 维 | 训练 {tr['loss']:.4f} | 验证（同样构造）{same['loss']:.4f} | 验证（部署时的前瞻）{dep['loss']:.4f}")

    # ---- 滞后检查：审计发现动作大约滞后一步起效（a_t 与 s_{t+2}-s_{t+1} 相关最高）。
    #      所以只提前看一步的真实状态 s_{t+1}，泄漏的动作信息有限；提前看两步的 s_{t+2} 应当泄漏得更多（假设，这里检验）。
    s_mu, s_sd = norm.obs_mean[512:], norm.obs_scale[512:]
    ns = lambda s: (torch.as_tensor(s, dtype=torch.float32) - s_mu) / s_sd
    sub = {}
    for part, t in T.items():
        r2 = t.row + 2
        ok = r2 < len(table.episode)
        ok[ok] = table.episode[r2[ok]] == t.episode[ok]
        k = np.where(ok)[0]
        d1, d2 = t.s_next[k] - t.s[k], table.state[r2[k]] - t.s[k]                  # 差值形式的前瞻：s_{t+1}-s_t、s_{t+2}-s_t
        sub[part] = {"X": data[part]["X"][k], "Y": data[part]["Y"][k], "s1": ns(t.s_next[k]), "s2": ns(table.state[r2[k]]), "d1": d1, "d2": d2}
    for key in ("d1", "d2"):                                                        # 差值用训练样本的均值与标准差标准化（只用训练集）
        mu, sd = sub["train"][key].mean(0), sub["train"][key].std(0) + 1e-6
        for part in sub:
            sub[part][key] = torch.as_tensor((sub[part][key] - mu) / sd, dtype=torch.float32)
    lag = []
    for name, key in (("base_sub", None), ("true_s_t+1", "s1"), ("true_s_t+2", "s2"), ("true_ds_t+1", "d1"), ("true_ds_t+2", "d2")):
        Xtr = sub["train"]["X"] if key is None else torch.cat([sub["train"]["X"], sub["train"][key]], dim=1)
        Xva = sub["val"]["X"] if key is None else torch.cat([sub["val"]["X"], sub["val"][key]], dim=1)
        tb.set_seed(SEED)
        model = bp.BCPolicy(Xtr.shape[1], cfg["model"]["hidden"], cfg["model"]["n_hidden_layers"]).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"])
        tb.train_loop(model, opt, tb.make_loader(Xtr, sub["train"]["Y"], BATCH, True, SEED), cfg, dev, UPDATES, log=None)
        ev2 = tb.evaluate(model, tb.make_loader(Xva, sub["val"]["Y"], 1024, False, SEED), cfg, dev)
        lag.append({"variant": name, "n_train": len(Xtr), "n_val": len(Xva), "val_loss": ev2["loss"], "val_cont": ev2["loss_cont"], "val_grip": ev2["loss_grip"]})
        print(f"  [滞后检查] {name:11s} 样本 训练 {len(Xtr)} / 验证 {len(Xva)} | 验证损失 {ev2['loss']:.4f}（连续 {ev2['loss_cont']:.4f}，夹爪 {ev2['loss_grip']:.4f}）")
    base_lag = lag[0]["val_loss"]
    for r in lag:
        r["vs_base"] = r["val_loss"] / base_lag

    base = next(r for r in results if r["variant"] == "base")["val_same"]
    for r in results:
        r["val_same_vs_base"] = r["val_same"] / base
        r["val_deploy_vs_base"] = r["val_deploy"] / base
    meta = {"updates": UPDATES, "batch": BATCH, "seed": SEED, "device": dev, "n_train_transitions": len(T["train"]), "n_val_transitions": len(T["val"]),
            "wm_lambdas": LAM, "note": "单种子的教学性诊断；线性 WM 在训练集上拟合，训练样本上的前瞻是样本内预测；每个变体只训练一次，最终步（第 500 步）的损失，没有按验证选 best"}
    OUT.joinpath("foresight-leak-demo.json").write_text(json.dumps({"meta": meta, "results": results, "lag_check": lag}, ensure_ascii=False, indent=1), encoding="utf-8")
    with open(OUT / "foresight-leak-demo.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
        w.writeheader()
        w.writerows([{k: (f"{v:.5g}" if isinstance(v, float) else v) for k, v in r.items()} for r in results])
    print("已写出", OUT / "foresight-leak-demo.json", "和 .csv")


if __name__ == "__main__":
    main()
