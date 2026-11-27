"""分析 D4 真实分支中动作差异与后果差异的关系，检查动作信息能否解释后果。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/analyze_action_effect.py

只读训练和验证分区（测试分区不碰）。输出 learning/reports/action-effect.json。
  1. 末端每一步、每 8 步、每 16 步移动多远（状态前 3 维是末端位置，先打印取值范围核对）；
  2. 每个 episode 夹爪开合切换几次（动作第 7 维的符号变化）；
  3. 当前动作 a_t 能多大程度上从历史线性猜出来：用 [s_t, a_{t-1}] 做岭回归（训练分区拟合、验证分区评估 R²）。
     如果很高，说明只用示教训练的动作条件 WM 可以“不看动作也能预测下一步”——它可能学会忽略动作输入。"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/denni/Job/learning/src")
import data_windows as dw

ROOT = Path("/home/denni/Job")


def ridge_r2(Xtr, Ytr, Xva, Yva, lam=1.0):
    """只用训练样本拟合标准化岭回归，计算留出后果的解释度。"""
    xm, xs, ym = Xtr.mean(0), Xtr.std(0) + 1e-8, Ytr.mean(0)
    A, B = (Xtr - xm) / xs, Ytr - ym
    W = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ B)
    P = ((Xva - xm) / xs) @ W + ym
    ss_res, ss_tot = ((Yva - P) ** 2).sum(0), ((Yva - Yva.mean(0)) ** 2).sum(0)
    return 1 - ss_res / ss_tot


def main():
    """组织本文件执行流程：分析 D4 真实分支中动作差异与后果差异的关系，检查动作信息能否解释后果。"""
    t = dw.load_table()
    sp = json.loads((ROOT / "learning/data/manifests/splits.json").read_text(encoding="utf-8"))["tasks"]
    parts = {k: sorted(e for v in sp.values() for e in v[k]) for k in ("train", "val")}
    S, A = np.asarray(t.state, float), np.asarray(t.action, float)
    print("状态前 3 维取值范围（应是末端位置，单位米）：", np.round(S[:, :3].min(0), 3), np.round(S[:, :3].max(0), 3))
    print("动作各维取值范围：", np.round(A.min(0), 3), np.round(A.max(0), 3))

    rows = lambda e: np.arange(t.first_row[e], t.first_row[e] + t.length[e])
    step, c8, c16, total, toggles, lengths = [], [], [], [], [], []
    for e in parts["train"] + parts["val"]:
        r = rows(e)
        p = S[r, :3]
        d = np.linalg.norm(np.diff(p, axis=0), axis=1)
        step += list(d)
        c8 += list(np.linalg.norm(p[8:] - p[:-8], axis=1))
        c16 += list(np.linalg.norm(p[16:] - p[:-16], axis=1))
        total.append(d.sum())
        toggles.append(int((np.diff(np.sign(A[r, 6])) != 0).sum()))
        lengths.append(len(r))
    q = lambda x: {k: round(float(np.percentile(np.asarray(x) * 100, v)), 2) for k, v in (("p10", 10), ("median", 50), ("p90", 90))}
    res = {"episodes": len(lengths), "episode_length": {"min": int(min(lengths)), "median": int(np.median(lengths)), "max": int(max(lengths))},
           "eef_move_cm_per_step": q(step), "eef_move_cm_over_8_steps": q(c8), "eef_move_cm_over_16_steps": q(c16),
           "eef_path_length_cm_per_episode": q(total),
           "gripper_toggles_per_episode": {"min": int(min(toggles)), "median": float(np.median(toggles)), "max": int(max(toggles))}}

    def xy(eps):
        """按回合提取当前状态、历史动作等不同输入及其下一步真实后果。"""
        X1, X2, X3, Y = [], [], [], []
        for e in eps:
            r = rows(e)
            X1.append(np.concatenate([S[r[1:]], A[r[:-1]]], 1))     # [s_t, a_{t-1}]
            X2.append(S[r[1:]])                                      # 只有 s_t
            X3.append(A[r[:-1]])                                     # 只有 a_{t-1}（“照着上一步做”）
            Y.append(A[r[1:]])
        return [np.concatenate(x) for x in (X1, X2, X3, Y)]

    tr, va = xy(parts["train"]), xy(parts["val"])
    names = ["dx", "dy", "dz", "rx", "ry", "rz", "grip"]
    for label, i in (("state_and_prev_action", 0), ("state_only", 1), ("prev_action_only", 2)):
        r2 = ridge_r2(tr[i], tr[3], va[i], va[3])
        res[f"r2_predict_a_t_from_{label}"] = {n: round(float(v), 3) for n, v in zip(names, r2)}
        print(f"用 {label} 线性预测 a_t 的验证 R²：", res[f"r2_predict_a_t_from_{label}"])
    for k in ("eef_move_cm_per_step", "eef_move_cm_over_8_steps", "eef_move_cm_over_16_steps", "eef_path_length_cm_per_episode", "gripper_toggles_per_episode", "episode_length"):
        print(k, res[k])
    out = ROOT / "learning/reports/action-effect.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写出", out)


if __name__ == "__main__":
    main()
