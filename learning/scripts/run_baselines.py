"""运行历史复制与线性残差预测基线，保存逐任务误差与统计区间。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python /home/denni/Job/learning/scripts/run_baselines.py

输出：learning/reports/one-step-baselines.csv（汇总表）、one-step-baselines.json（每维明细、交叉验证曲线、清单与预算）。
只读训练和验证分区；测试分区不加载。再运行 check_baselines.py 做核对。"""
import csv
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/denni/Job/learning/src")
import data_windows as dw
import prediction_baselines as pb

LEARN = Path("/home/denni/Job/learning")
OUT_CSV, OUT_JSON = LEARN / "reports/one-step-baselines.csv", LEARN / "reports/one-step-baselines.json"
LAMBDAS = [float(x) for x in np.logspace(-2, 5, 15)]     # 正则强度候选：0.01 … 100000（对数等距）
FOLDS, CV_SEED = 5, 7
PRIMARY_CAMERA = "image"                                 # 事先定好：主表用第三人称相机；腕部相机只作补充，不按验证结果挑
METHODS = ("copy", "ridge_no_action", "ridge_with_action")


def main():
    """组织本文件执行流程：运行历史复制与线性残差预测基线，保存逐任务误差与统计区间。"""
    table = dw.load_table()
    doc = json.loads((LEARN / "data/manifests/splits.json").read_text(encoding="utf-8"))
    parts = {k: sorted(e for t in doc["tasks"].values() for e in t[k]) for k in ("train", "val", "test")}
    assert not (set(parts["train"]) & set(parts["val"])) and not (set(parts["train"]) & set(parts["test"])) and not (set(parts["val"]) & set(parts["test"]))
    used = parts["train"] + parts["val"]                 # 测试分区不加载

    rows_csv, detail, boot = [], {}, {}
    for cam in pb.CAMERAS:
        z_rows = pb.load_feature_rows(table, cam, used)
        T_tr, T_va = pb.build_transitions(table, z_rows, parts["train"]), pb.build_transitions(table, z_rows, parts["val"])
        sc = pb.fit_scales(table, z_rows, parts["train"], T_tr)
        print(f"\n=== 相机 {cam}（{pb.CAMERAS[cam]}）：训练转移 {len(T_tr)}、验证转移 {len(T_va)}、训练 episode {len(parts['train'])}、验证 episode {len(parts['val'])}")

        preds, info = {"copy": pb.copy_predict(T_va)}, {"copy": {"fit_seconds": 0.0, "n_params": 0, "input_dim": 0, "lambda_latent": None, "lambda_state": None}}
        for name, use_action in (("ridge_no_action", False), ("ridge_with_action", True)):
            model, meta = pb.fit_and_time(T_tr, sc, LAMBDAS, use_action, FOLDS, CV_SEED)
            preds[name], info[name] = model.predict(T_va), meta
            edge = [k for k, v in (("latent", meta["lambda_latent"]), ("state", meta["lambda_state"])) if v in (LAMBDAS[0], LAMBDAS[-1])]
            print(f"  {name}: λ(latent)={meta['lambda_latent']:.3g}  λ(state)={meta['lambda_state']:.3g}  拟合 {meta['fit_seconds']:.2f}s  参数 {meta['n_params']}"
                  + (f"  ⚠ {edge} 的 λ 落在候选网格边缘" if edge else ""))

        scopes = {"all": np.ones(len(T_va), bool), "task34": T_va.task == 34, "task38": T_va.task == 38}
        per_dim = {}
        for scope, m in scopes.items():
            Tm = T_va.take(m)
            res = {name: pb.mse_per_dim(Tm, p[0][m], p[1][m], sc) for name, p in preds.items()}
            per_dim[scope] = res
            per_tr = {name: pb.sq_err_per_transition(Tm, p[0][m], p[1][m], sc) for name, p in preds.items()}
            for target, idx in (("latent", 0), ("state", 1)):
                base = res["copy"][idx].mean()
                for name in METHODS:
                    v = res[name][idx].mean()
                    lo, hi = (1.0, 1.0) if name == "copy" else pb.bootstrap_ratio(per_tr[name][idx], per_tr["copy"][idx], Tm.episode)
                    boot[(cam, scope, target, name)] = (v / base, lo, hi)
                    rows_csv.append({"camera": cam, "camera_role": "primary" if cam == PRIMARY_CAMERA else "supplementary", "scope": scope, "target": target,
                                     "method": name, "n_val_transitions": int(m.sum()), "n_val_episodes": len(set(T_va.episode[m].tolist())),
                                     "mse_mean": f"{v:.6g}", "ratio_vs_copy": f"{v / base:.4f}", "ratio_ci95_low": f"{lo:.4f}", "ratio_ci95_high": f"{hi:.4f}",
                                     "lambda": "" if name == "copy" else f"{info[name]['lambda_' + target]:.4g}",
                                     "n_train_transitions": len(T_tr), "n_train_episodes": len(parts["train"]),
                                     "input_dim": info[name]["input_dim"], "n_params": info[name]["n_params"], "fit_seconds": f"{info[name]['fit_seconds']:.2f}"})
        # 屏幕上打印全体验证转移的结果
        print(f"  验证集（全体 {len(T_va)} 个转移），误差单位 = 训练分区该量自己的标准差：")
        print(f"    {'':<20}{'latent MSE':>12}{'比复制':>9}   {'state MSE':>12}{'比复制':>9}")
        for name in METHODS:
            rz, rs = per_dim["all"][name][0].mean(), per_dim["all"][name][1].mean()
            bz, bs = boot[(cam, "all", "latent", name)], boot[(cam, "all", "state", name)]
            print(f"    {name:<20}{rz:>12.5f}{rz / per_dim['all']['copy'][0].mean():>9.3f} [{bz[1]:.3f},{bz[2]:.3f}]   {rs:>12.5f}{rs / per_dim['all']['copy'][1].mean():>9.3f} [{bs[1]:.3f},{bs[2]:.3f}]")
        # 用动作 vs 不用动作（配对：同一批验证转移）：比值 <1 表示动作带来额外改进
        Ta = T_va
        pt = {n: pb.sq_err_per_transition(Ta, p[0], p[1], sc) for n, p in preds.items()}
        act = {tg: (pt["ridge_with_action"][i].sum() / pt["ridge_no_action"][i].sum(), *pb.bootstrap_ratio(pt["ridge_with_action"][i], pt["ridge_no_action"][i], Ta.episode))
               for tg, i in (("latent", 0), ("state", 1))}
        print("    用动作 / 不用动作 的误差比 [95% 区间，按 episode 重抽样]：" + "；".join(f"{tg} {v[0]:.3f} [{v[1]:.3f},{v[2]:.3f}]" for tg, v in act.items()))

        ratio_lat = per_dim["all"]["ridge_with_action"][0] / per_dim["all"]["copy"][0]
        detail[cam] = {
            "n_train_transitions": len(T_tr), "n_val_transitions": len(T_va),
            "action_vs_no_action_error_ratio": {tg: {"ratio": round(float(v[0]), 4), "ci95": [round(v[1], 4), round(v[2], 4)]} for tg, v in act.items()},
            "fit": {n: {k: v for k, v in i.items() if k != "cv"} for n, i in info.items()},
            "cv_curves": {n: {t: {f"{l:.4g}": round(c, 6) for l, c in curve.items()} for t, curve in info[n]["cv"].items()} for n in ("ridge_no_action", "ridge_with_action")},
            "state_per_dim_mse": {n: [round(float(x), 6) for x in per_dim["all"][n][1]] for n in METHODS},
            "latent_per_dim_ratio_with_action_vs_copy": {"min": round(float(ratio_lat.min()), 4), "median": round(float(np.median(ratio_lat)), 4), "max": round(float(ratio_lat.max()), 4),
                                                         "n_dims_worse_than_copy": int((ratio_lat > 1).sum()), "n_dims": int(len(ratio_lat))},
        }

    meta = {"created": str(date.today()), "unit": "误差除以训练分区里该量（z 的每一维 / 状态的每一维）自己的标准差，再平方取均值",
            "target": "下一步 (z_{t+1}, s_{t+1})；线性模型预测 Δ=下一步-当前 的标准化值，再加回当前",
            "seed_split": doc["meta"]["seed"], "splits_revision": doc["meta"]["revision"], "cv": {"folds": FOLDS, "seed": CV_SEED, "lambdas": LAMBDAS, "grouped_by": "episode", "uses_val": False},
            "ci": "ratio_ci95_*：对验证 episode 整条有放回重抽样 2000 次（种子 7）得到的 2.5%–97.5% 分位数；只量化'换一批验证 episode 结果会晃多少'，不含训练随机性",
            "partitions_used": ["train", "val"], "test_partition_loaded": False,
            "train_episodes_sha256": dw.episodes_digest(parts["train"]), "val_episodes_sha256": dw.episodes_digest(parts["val"]),
            "val_episodes": parts["val"], "primary_camera": PRIMARY_CAMERA, "methods": list(METHODS),
            "note": "ridge_no_action 是补充对照（不看动作能预测多少）；腕部相机为补充，主表相机在跑之前就已确定。"}
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_csv[0]), lineterminator="\n")      # 仓库约定 LF（csv 模块默认写 CRLF）
        w.writeheader()
        w.writerows(rows_csv)
    OUT_JSON.write_text(json.dumps({"meta": meta, "cameras": detail}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n已写出", OUT_CSV, "和", OUT_JSON)


if __name__ == "__main__":
    main()
