"""验证一步预测基线的数据划分、岭回归、误差计算和统计接口。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python /home/denni/Job/learning/scripts/check_baselines.py

检查内容（对应路线图 d2-h6 的"检查"）：
  A. 目标确实是 t+1，样本清单和单位对两个基线是同一份；
  B. 手算两条转移：用另一条代码路径（直接读 parquet 和 npz）算出复制基线的误差，与库函数对比；
  C. 训练统计只来自训练分区：与 d2-h4 的 train_stats.json 对得上，没有测试 episode 被加载；
  D. 零动作、重复状态、零方差维度时预测仍是有限值；
  E. 线性模型本身没写错：与独立实现（数据增广 + 最小二乘）一致；λ 极大时退化成复制；
  F. 对照：把训练集的动作打乱后，"带动作"的优势应消失。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/denni/Job/learning/src")
import data_windows as dw
import prediction_baselines as pb

LEARN = Path("/home/denni/Job/learning")
results = []


def check(name, ok, detail=""):
    """检查给定条件并记录结果；失败时保留诊断提示。"""
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  —  {detail}" if detail else ""))


table = dw.load_table()
doc = json.loads((LEARN / "data/manifests/splits.json").read_text(encoding="utf-8"))
parts = {k: sorted(e for t in doc["tasks"].values() for e in t[k]) for k in ("train", "val", "test")}
used = parts["train"] + parts["val"]
CAM = "image"
z_rows = pb.load_feature_rows(table, CAM, used)
T_tr, T_va = pb.build_transitions(table, z_rows, parts["train"]), pb.build_transitions(table, z_rows, parts["val"])
sc = pb.fit_scales(table, z_rows, parts["train"], T_tr)

# ---------------------------------------------------------------- A. 目标与样本清单
print("== A. 目标是 t+1；两个基线用同一份样本与单位")
check("验证转移数 = 各验证 episode 的 (长度-1) 之和", len(T_va) == sum(table.length[e] - 1 for e in parts["val"]),
      f"{len(T_va)} 个")
check("每个转移的下一行是同一 episode 的 t+1", (table.episode[T_va.row + 1] == T_va.episode).all() and (table.frame[T_va.row + 1] == T_va.frame + 1).all())
check("目标 s_next 取的是表中下一行的状态", np.array_equal(T_va.s_next, table.state[T_va.row + 1]))
z_of = lambda e, t: np.load(pb.FEATURE_DIR / f"{CAM}_ep{e:04d}.npz")["features"][t].astype(np.float64)
i = len(T_va) // 3
check("目标 z_next 取的是缓存里同一 episode 的第 t+1 帧特征", np.array_equal(T_va.z_next[i], z_of(int(T_va.episode[i]), int(T_va.frame[i]) + 1)))
cz, cs = pb.copy_predict(T_va)
check("复制基线预测 = 当前的 z、s", np.array_equal(cz, T_va.z) and np.array_equal(cs, T_va.s))
m0 = pb.LinearResidual(1.0, 1.0).fit(T_tr, sc)
pz, ps = m0.predict(T_va)
check("线性模型与复制基线的预测形状相同（同一批样本）", pz.shape == cz.shape and ps.shape == cs.shape)
edz, eds = pb.mse_per_dim(T_va, cz, cs, sc)
# 若目标错成 t+2：复制基线的 state 误差应明显变大（约 3~4 倍）——用来证明上面取的确实是 t+1
row2 = T_va.row[table.frame[T_va.row] + 2 < np.array([table.length[int(e)] for e in T_va.episode])]
tgt2 = table.state[row2 + 2]
mse_t2 = ((((tgt2 - table.state[row2]) / (sc.s_std + pb.EPS)) ** 2).mean())
check("t+1 目标的复制误差明显小于 t+2 目标", eds.mean() < 0.5 * mse_t2, f"t+1: {eds.mean():.5f}  t+2: {mse_t2:.5f}")

ez_t, es_t = pb.sq_err_per_transition(T_va, cz, cs, sc)
check("逐转移误差的平均 = 逐维误差的平均（两种算法一致）", np.isclose(ez_t.mean(), edz.mean(), rtol=1e-12) and np.isclose(es_t.mean(), eds.mean(), rtol=1e-12))
lo, hi = pb.bootstrap_ratio(es_t, es_t, T_va.episode)
check("区间：自己比自己恒为 1", np.isclose(lo, 1.0) and np.isclose(hi, 1.0))
pe_z, pe_s = pb.sq_err_per_transition(T_va, pz, ps, sc)
lo, hi = pb.bootstrap_ratio(pe_s, es_t, T_va.episode)
point = pe_s.sum() / es_t.sum()
check("区间：包含点估计，且下限 < 上限（14 个验证 episode 的波动不为 0）", lo <= point <= hi and lo < hi, f"点估计 {point:.3f}，区间 [{lo:.3f}, {hi:.3f}]")

# ---------------------------------------------------------------- B. 手算两条转移（独立代码路径）
print("\n== B. 手算两条验证转移（直接读 parquet / npz，不经过库函数）")
raw = pd.concat([pd.read_parquet(p) for p in sorted((dw.DATA_DIR / "data").rglob("*.parquet"))], ignore_index=True)
stats = json.loads((LEARN / "data/manifests/train_stats.json").read_text(encoding="utf-8"))
s_std = np.array(stats["state"]["std"]) + dw.EPS
picks = []
for task in (34, 38):                                     # 每个任务各取一条验证 episode 里的一个转移
    e = doc["tasks"][str(task)]["val"][0]
    picks.append((e, 7 if task == 34 else 20))
for e, t in picks:
    ep = raw[raw.episode_index == e].sort_values("frame_index")
    s0, s1 = np.asarray(ep.iloc[t]["observation.state"], float), np.asarray(ep.iloc[t + 1]["observation.state"], float)
    hand_state = (((s1 - s0) / s_std) ** 2).mean()                 # 手算：复制基线的 state 误差 = ((s_{t+1}-s_t)/σ)²
    f = np.load(pb.FEATURE_DIR / f"{CAM}_ep{e:04d}.npz")["features"].astype(np.float64)
    hand_z = (((f[t + 1] - f[t]) / (sc.z_std + dw.EPS)) ** 2).mean()
    k = np.where((T_va.episode == e) & (T_va.frame == t))[0][0]
    lib_state = (((cs[k] - T_va.s_next[k]) / (sc.s_std + dw.EPS)) ** 2).mean()
    lib_z = (((cz[k] - T_va.z_next[k]) / (sc.z_std + dw.EPS)) ** 2).mean()
    print(f"   episode {e} 第 {t}→{t + 1} 步：state 手算 {hand_state:.6f} / 库 {lib_state:.6f}；latent 手算 {hand_z:.6f} / 库 {lib_z:.6f}")
    check(f"episode {e} t={t}：复制基线 state 误差手算 = 库", np.isclose(hand_state, lib_state, rtol=1e-9, atol=0))
    check(f"episode {e} t={t}：复制基线 latent 误差手算 = 库", np.isclose(hand_z, lib_z, rtol=1e-9, atol=0))

# ---------------------------------------------------------------- C. 训练统计只来自训练分区
print("\n== C. 训练统计只来自训练分区")
check("训练/验证/测试 episode 两两无交集", not (set(parts["train"]) & set(parts["val"])) and not (set(parts["train"]) & set(parts["test"])) and not (set(parts["val"]) & set(parts["test"])))
check("训练 episode 的指纹与 d2-h4 的 train_stats.json 一致", dw.episodes_digest(parts["train"]) == stats["episodes_sha256"])
check("状态均值/标准差与 train_stats.json 一致", np.allclose(sc.s_mean, stats["state"]["mean"], rtol=0, atol=1e-12) and np.allclose(sc.s_std, stats["state"]["std"], rtol=0, atol=1e-12))
check("动作均值/标准差与 train_stats.json 一致", np.allclose(sc.a_mean, stats["action"]["mean"], rtol=0, atol=1e-12) and np.allclose(sc.a_std, stats["action"]["std"], rtol=0, atol=1e-12))
check("Δ状态标准差与 train_stats.json 一致", np.allclose(sc.ds_std, stats["delta_state"]["std"], rtol=0, atol=1e-12))
test_rows = np.isin(table.episode, parts["test"])
check("没有加载测试 episode 的特征（对应行仍是 NaN）", np.isnan(z_rows[test_rows]).all())
check("训练与验证转移里没有 NaN", np.isfinite(T_tr.z).all() and np.isfinite(T_va.z).all() and np.isfinite(T_tr.z_next).all() and np.isfinite(T_va.z_next).all())
shifted = pb.Scales(*[getattr(sc, f) + (100.0 if f == "z_mean" else 0) for f in sc.__dataclass_fields__])
check("标准化确实用 sc（改均值会改变设计矩阵）", not np.allclose(pb.design_matrix(T_va, sc), pb.design_matrix(T_va, shifted)))
rpt = json.loads((LEARN / "reports/one-step-baselines.json").read_text(encoding="utf-8"))["meta"]
check("报告记录的验证清单 = 当前验证分区，且标明未加载测试分区", rpt["val_episodes"] == parts["val"] and rpt["test_partition_loaded"] is False and rpt["cv"]["uses_val"] is False)

# ---------------------------------------------------------------- D. 有限值
print("\n== D. 零动作、重复状态、零方差维度")
Tz = T_va.take(np.arange(len(T_va)) < 50)
Tz.a = np.zeros_like(Tz.a)                                  # 动作全为 0
pz0, ps0 = m0.predict(Tz)
check("零动作：预测有限", np.isfinite(pz0).all() and np.isfinite(ps0).all())
Tr = T_va.take(np.arange(len(T_va)) < 50)
Tr.s, Tr.s_next, Tr.z, Tr.z_next, Tr.a = [np.repeat(x[:1], 50, 0) for x in (Tr.s, Tr.s_next, Tr.z, Tr.z_next, Tr.a)]    # 50 个完全相同的转移（状态、特征、动作都相同）
pzr, psr = m0.predict(Tr)
check("重复状态（50 个完全相同的转移）：预测有限且彼此相同", np.isfinite(pzr).all() and np.allclose(pzr, pzr[:1]) and np.allclose(psr, psr[:1]))
ez, es = pb.mse_per_dim(Tr, pzr, psr, sc)
check("重复状态：误差有限", np.isfinite(ez).all() and np.isfinite(es).all())
T_c = T_tr.take(np.ones(len(T_tr), bool))
T_c.a = np.zeros_like(T_c.a)                                # 训练里动作一整列常数 0 → 动作维零方差
sc_c = pb.fit_scales(table, z_rows, parts["train"], T_c)
sc_c.a_std = np.zeros_like(sc_c.a_std)                      # 强制零方差，检查 eps 兜底
mc = pb.LinearResidual(10.0, 10.0).fit(T_c, sc_c)
pzc, psc = mc.predict(T_va)
check("训练时动作维零方差：标准化加 eps 兜底，预测仍有限", np.isfinite(pzc).all() and np.isfinite(psc).all())

# ---------------------------------------------------------------- E. 线性模型本身
print("\n== E. 岭回归与独立实现一致；λ 极大时退化为复制")
X = pb.design_matrix(T_tr, sc)
_, Ys = pb.delta_targets(T_tr, sc)
lam = 100.0
r = pb.Ridge(lam).fit(X, Ys)
Xc, Yc = X - X.mean(0), Ys - Ys.mean(0)
aug = np.vstack([Xc, np.sqrt(lam) * np.eye(X.shape[1])])     # 岭回归 = 在数据下面叠上 √λ·I 行再做普通最小二乘
W_ref = np.linalg.lstsq(aug, np.vstack([Yc, np.zeros((X.shape[1], Yc.shape[1]))]), rcond=None)[0]
check("岭回归 W 与“数据增广 + lstsq”一致", np.allclose(r.W, W_ref, atol=1e-8), f"最大差 {np.abs(r.W - W_ref).max():.2e}")
big = pb.LinearResidual(1e16, 1e16).fit(T_tr, sc)       # λ 足够大，W 小到可忽略（1e12 时 W 约 1e-8，仍会让预测偏 1e-9 量级）
bz, bs = big.predict(T_va)
mz, ms = pb.mse_per_dim(T_va, bz, bs, sc)
check("λ→∞：线性模型的预测 = 当前 + 训练平均变化量（W 被压成 0，只剩不被惩罚的截距）",
      np.allclose(bz, T_va.z + sc.dz_mean, atol=1e-8) and np.allclose(bs, T_va.s + sc.ds_mean, atol=1e-10),
      f"误差比复制：latent {mz.mean() / edz.mean():.3f}，state {ms.mean() / eds.mean():.3f}（<1 是因为平均变化量不为 0，即存在固定方向的漂移）")
lam_z, lam_s, _ = pb.select_lambdas(T_tr, sc, [float(x) for x in np.logspace(-2, 5, 15)], True)
check("选出的 λ 不在候选网格边缘（否则说明网格范围可能不够）", 1e-2 < lam_z < 1e5 and 1e-2 < lam_s < 1e5, f"λ_latent={lam_z:.3g}，λ_state={lam_s:.3g}")

# ---------------------------------------------------------------- F. 打乱动作的对照
print("\n== F. 对照：训练集里把动作打乱，动作的优势应消失")
rng = np.random.default_rng(0)
T_sh = T_tr.take(np.ones(len(T_tr), bool))
T_sh.a = T_sh.a[rng.permutation(len(T_sh))]
real = pb.LinearResidual(lam_z, lam_s, True).fit(T_tr, sc)
shuf = pb.LinearResidual(lam_z, lam_s, True).fit(T_sh, sc)
noact = pb.LinearResidual(lam_z, lam_s, False).fit(T_tr, sc)
get = lambda mdl: pb.mse_per_dim(T_va, *mdl.predict(T_va), sc)
(rz_, rs_), (sz_, ss_), (nz_, ns_) = get(real), get(shuf), get(noact)
print(f"   state MSE：真动作 {rs_.mean():.5f}，打乱动作 {ss_.mean():.5f}，不用动作 {ns_.mean():.5f}，复制 {eds.mean():.5f}")
check("打乱动作后 state 误差明显变差（>2 倍），接近不用动作", ss_.mean() > 2 * rs_.mean() and abs(ss_.mean() / ns_.mean() - 1) < 0.2)

print(f"\n== 汇总：{sum(results)}/{len(results)} 项通过" + ("" if all(results) else "，有失败项"))
sys.exit(0 if all(results) else 1)
