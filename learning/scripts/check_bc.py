"""d3-h2 核对：行为克隆策略的接口、数据对齐、统计来源、编码器冻结、checkpoint。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python /home/denni/Job/learning/scripts/check_bc.py

检查内容（对应路线图 d3-h2 的"检查"，另加几项我认为必要的）：
  A. 接口：batch 输出 [B,7]，损失与梯度有限，参数个数与公式一致，hidden ≤ 256；
  B. 数据：样本数、对齐（独立读 parquet 和 npz 手算）、动作来自 t 而不是 t+1、测试分区未加载、标准化与反标准化互逆、夹爪原样；
  C. 统计只来自训练分区；
  D. 编码器冻结：模型里没有编码器参数，训练前后特征文件不变；
  E. checkpoint：字段齐全；重载后同样输入预测一致；优化器状态也被恢复（续训一步与不中断一致）；缺字段会被拒绝；
  F. 训练循环：同一批上能降低损失；固定种子可复现；评估函数与整批一次算一致。
"""
import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
import bc_policy as bp
import data_windows as dw
import prediction_baselines as pb
import train_bc as tb

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  —  {detail}" if detail else ""))


cfg = tb.load_config()
dev = "cuda" if torch.cuda.is_available() else "cpu"
tb.set_seed(cfg["seed"])
bundle = tb.build_data(cfg)
D, norm, idx = bundle["data"], bundle["normalizer"], bundle["stats_index"]
Xtr, Ytr = D["train"]["X"], D["train"]["Y"]
table = dw.load_table()
splits = json.loads((tb.ROOT / cfg["data"]["splits"]).read_text(encoding="utf-8"))
parts = bundle["parts"]
stats = json.loads((tb.ROOT / cfg["data"]["train_stats"]).read_text(encoding="utf-8"))

# ---------------------------------------------------------------- A. 接口
print("== A. 接口与形状")
model = tb.build_model(cfg).to(dev)
opt = tb.build_optimizer(cfg, model)
check("配置：input_dim = 512 × 相机数 + 8，hidden ≤ 256", cfg["model"]["input_dim"] == 512 * len(cfg["data"]["cameras"]) + 8 and cfg["model"]["hidden"] <= 256,
      f"{cfg['model']['input_dim']}，hidden={cfg['model']['hidden']}")
loader = tb.make_loader(Xtr, Ytr, cfg["train"]["batch_size"], True, cfg["seed"])
x, y = next(iter(loader))
out = model(x.to(dev))
check("batch 输出形状 [B, 7]", tuple(out.shape) == (x.shape[0], 7), str(tuple(out.shape)))
loss, parts_l = bp.bc_loss(out, y.to(dev), cfg["loss"]["grip_weight"])
loss.backward()
grads = [p.grad for p in model.parameters()]
check("损失有限；每个参数都有梯度且梯度有限", bool(torch.isfinite(loss)) and all(g is not None and torch.isfinite(g).all() for g in grads), f"loss={loss.item():.4f}")
d_in, h, a_dim = cfg["model"]["input_dim"], cfg["model"]["hidden"], cfg["model"]["action_dim"]
want = (d_in * h + h) + (h * h + h) + (h * a_dim + a_dim)
check("参数个数 = 公式（520→256→256→7 共 200967）", sum(p.numel() for p in model.parameters()) == want == 200967, f"{sum(p.numel() for p in model.parameters())}")
check("总损失 = 连续 6 维 MSE + grip_weight × 夹爪 MSE", abs(loss.item() - (parts_l["loss_cont"].item() + cfg["loss"]["grip_weight"] * parts_l["loss_grip"].item())) < 1e-6)
manual_cont = ((out[:, :6] - y.to(dev)[:, :6]) ** 2).mean().item()
check("连续分项的损失与手算一致", abs(parts_l["loss_cont"].item() - manual_cont) < 1e-6)
manual_grip = ((out[:, 6] - y.to(dev)[:, 6]) ** 2).mean().item()
check("夹爪分项的损失与手算一致（只看第 7 维）", abs(parts_l["loss_grip"].item() - manual_grip) < 1e-6)

# ---------------------------------------------------------------- B. 数据与对齐
print("\n== B. 数据与对齐")
n_tr = sum(table.length[e] for e in parts["train"])
n_va = sum(table.length[e] for e in parts["val"])
check("训练／验证样本数 = 各 episode 帧数之和（每帧一个样本，含最后一帧）", len(Xtr) == n_tr and len(D["val"]["X"]) == n_va, f"{len(Xtr)} / {len(D['val']['X'])}")
check("只加载了训练和验证分区", set(D) == {"train", "val"} and not (set(D["train"]["episode"].tolist()) & set(parts["test"])) and not (set(D["val"]["episode"].tolist()) & set(parts["test"])))
check("所有观测和动作都是有限数（没有用到未加载的 NaN 行）", all(torch.isfinite(D[p][k]).all() for p in D for k in ("X", "Y")))
raw = pd.concat([pd.read_parquet(p) for p in sorted((dw.DATA_DIR / "data").rglob("*.parquet"))], ignore_index=True)
rng = np.random.default_rng(0)
for pick in rng.choice(len(Xtr), 3, replace=False):
    e, t = int(D["train"]["episode"][pick]), int(D["train"]["frame"][pick])
    ep = raw[raw.episode_index == e].sort_values("frame_index")
    s_t = np.asarray(ep.iloc[t]["observation.state"], float)
    a_t = np.asarray(ep.iloc[t]["action"], float)
    z_t = np.load(tb.ROOT / cfg["data"]["feature_dir"] / f"image_ep{e:04d}.npz")["features"][t].astype(float)
    obs = torch.as_tensor(np.concatenate([z_t, s_t]), dtype=torch.float32)
    want_x = norm.norm_obs(obs)
    want_y = norm.norm_action(torch.as_tensor(a_t, dtype=torch.float32))
    a_next = np.asarray(ep.iloc[min(t + 1, len(ep) - 1)]["action"], float)
    other_y = norm.norm_action(torch.as_tensor(a_next, dtype=torch.float32))
    ok = torch.allclose(Xtr[pick], want_x, atol=1e-5) and torch.allclose(Ytr[pick], want_y, atol=1e-5)
    differs = t == len(ep) - 1 or not torch.allclose(Ytr[pick], other_y, atol=1e-5)
    check(f"手算对齐：episode {e} 第 {t} 帧——观测 (z_t, s_t) 与标签 a_t 来自同一行，且标签不是 a_{{t+1}}", ok and differs)
state_part = Xtr[:, -8:] * norm.obs_scale[-8:] + norm.obs_mean[-8:]
check("观测的最后 8 维还原后就是状态 s_t", torch.allclose(state_part, torch.as_tensor(table.state[D["train"]["rows"]], dtype=torch.float32), atol=1e-4))
a_raw = torch.as_tensor(table.action[D["train"]["rows"]], dtype=torch.float32)
check("动作：反标准化(标准化(a)) ≈ a（最大差 < 1e-5）", (norm.denorm_action(norm.norm_action(a_raw)) - a_raw).abs().max().item() < 1e-5)
check("夹爪（第 7 维）原样：均值 0、尺度 1，标签只有 ±1", norm.act_mean[6].item() == 0 and norm.act_scale[6].item() == 1 and set(torch.unique(Ytr[:, 6]).tolist()) == {-1.0, 1.0})
check("连续 6 维训练集标准化后均值≈0、标准差≈1", Ytr[:, :6].mean(0).abs().max().item() < 1e-4 and (Ytr[:, :6].std(0, unbiased=False) - 1).abs().max().item() < 1e-3)
pa = bp.predict_action(model, norm, torch.as_tensor(np.concatenate([np.zeros(512), table.state[0]]), dtype=torch.float32)[None].to(dev))
check("predict_action 输出 (1,7)，原始单位并裁剪在 [-1, 1] 内", tuple(pa.shape) == (1, 7) and pa.abs().max().item() <= 1.0 and torch.isfinite(pa).all())
big = bp.predict_action(model, norm, torch.full((2, 520), 1e4).to(dev))
check("极端输入下输出仍被裁剪在 [-1, 1] 内", big.abs().max().item() <= 1.0)

# ---------------------------------------------------------------- C. 统计只来自训练分区
print("\n== C. 统计只来自训练分区")
check("训练 episode 的摘要与 train_stats.json 一致", stats["episodes_sha256"] == idx["train_episodes_sha256"] == dw.episodes_digest(parts["train"]))
in_tr = np.isin(table.episode, parts["train"])
check("动作连续 6 维的均值／尺度 = train_stats.json 的均值／(标准差+eps)",
      np.allclose(norm.act_mean[:6].numpy(), stats["action"]["mean"][:6], atol=1e-6) and np.allclose(norm.act_scale[:6].numpy(), np.array(stats["action"]["std"][:6]) + cfg["data"]["eps"], atol=1e-6))
check("状态的均值／尺度 = train_stats.json", np.allclose(norm.obs_mean[-8:].numpy(), stats["state"]["mean"], atol=1e-6) and np.allclose(norm.obs_scale[-8:].numpy(), np.array(stats["state"]["std"]) + cfg["data"]["eps"], atol=1e-6))
Zt = pb.load_feature_rows(table, "image", parts["train"], tb.ROOT / cfg["data"]["feature_dir"])
check("视觉特征 z 的均值／标准差只用训练 episode（独立重算一致）", np.allclose(norm.obs_mean[:512].numpy(), Zt[in_tr].mean(0), atol=1e-5) and np.allclose(norm.obs_scale[:512].numpy(), Zt[in_tr].std(0) + cfg["data"]["eps"], atol=1e-5))
used_all = parts["train"] + parts["val"]
Zall = pb.load_feature_rows(table, "image", used_all, tb.ROOT / cfg["data"]["feature_dir"])
in_all = np.isin(table.episode, used_all)
check("如果把验证集也算进统计，均值会不同（说明统计对来源敏感，上面的检查有意义）", not np.allclose(Zall[in_all].mean(0), Zt[in_tr].mean(0), atol=1e-6))
vx = D["val"]["X"]
print(f"  （信息）验证集标准化后：|x| 最大 {vx.abs().max().item():.1f}，超过 10 的元素占 {(vx.abs() > 10).float().mean().item():.4%}；训练集 |x| 最大 {Xtr.abs().max().item():.1f}")
zero = bp.Normalizer.from_train_stats(np.zeros(2), np.zeros(2), np.zeros(1), np.zeros(1), np.zeros(7), np.zeros(7), 1e-6)
check("训练统计里出现零方差维度时，标准化仍然有限", torch.isfinite(zero.norm_obs(torch.ones(3, 3))).all() and torch.isfinite(zero.norm_action(torch.ones(3, 7))).all())

# ---------------------------------------------------------------- D. 编码器冻结
print("\n== D. 编码器冻结")
check("策略里没有任何卷积层（编码器不在模型里）", not any(isinstance(m, torch.nn.Conv2d) for m in model.modules()) and all(n.startswith("net.") for n, _ in model.named_parameters()))
feat_files = sorted((tb.ROOT / cfg["data"]["feature_dir"]).glob("image_ep*.npz"))[:3]
hash_files = lambda: [hashlib.sha256(f.read_bytes()).hexdigest() for f in feat_files]
h0 = hash_files()
m_tmp = tb.build_model(cfg).to(dev)
o_tmp = tb.build_optimizer(cfg, m_tmp)
tb.train_loop(m_tmp, o_tmp, loader, cfg, dev, 5, log=None)
check("训练若干步之后，缓存的特征文件逐字节不变", h0 == hash_files())
check("特征张量本身不需要梯度（是固定输入）", not Xtr.requires_grad and not Ytr.requires_grad)

# ---------------------------------------------------------------- E. checkpoint
print("\n== E. checkpoint")
cpu_model = tb.build_model(cfg)
cpu_opt = tb.build_optimizer(cfg, cpu_model)
cpu_loader = tb.make_loader(Xtr, Ytr, cfg["train"]["batch_size"], True, cfg["seed"])
batches = [b for _, b in zip(range(3), cpu_loader)]
tb.train_step(cpu_model, cpu_opt, batches[0], cfg, "cpu")
with tempfile.TemporaryDirectory() as td:
    path = Path(td) / "c.pt"
    tb.save_checkpoint(path, cpu_model, cpu_opt, 1, cfg, norm, idx)
    ck = torch.load(path, map_location="cpu", weights_only=True)
    check("checkpoint 字段齐全：model、optimizer、step、config、normalizer、stats_index、input_dim", all(k in ck for k in tb.CKPT_KEYS), str(sorted(ck)))
    check("checkpoint 里记录了配置与统计索引（训练 episode 摘要、train_stats 文件哈希）", ck["config"]["seed"] == cfg["seed"] and ck["stats_index"]["train_episodes_sha256"] == idx["train_episodes_sha256"] and len(ck["stats_index"]["train_stats_file_sha256"]) == 64)
    m2, o2, n2, step2, _ = tb.load_checkpoint(path, "cpu")
    xb = batches[1][0]
    with torch.no_grad():
        d_pred = (cpu_model.eval()(xb) - m2.eval()(xb)).abs().max().item()
    check("重载后，同样输入的预测一致（最大差 < 1e-6）", d_pred < 1e-6 and step2 == 1, f"{d_pred:.2e}")
    check("重载后的标准化参数与保存时一致", all(torch.equal(norm.state_dict()[k], n2.state_dict()[k]) for k in norm.state_dict()))
    tb.train_step(cpu_model, cpu_opt, batches[1], cfg, "cpu")                 # 原模型继续训练一步
    tb.train_step(m2, o2, batches[1], cfg, "cpu")                             # 重载的模型用同一批继续一步
    dpar = max((a - b).abs().max().item() for a, b in zip(cpu_model.parameters(), m2.parameters()))
    check("续训一步：重载后的参数与不中断训练的一致（说明优化器状态也被恢复）", dpar < 1e-7, f"最大差 {dpar:.2e}")
    bad = {k: v for k, v in ck.items() if k != "optimizer"}
    torch.save(bad, Path(td) / "bad.pt")
    try:
        tb.load_checkpoint(Path(td) / "bad.pt")
        refused = False
    except AssertionError:
        refused = True
    check("缺少字段的 checkpoint 会被拒绝（而不是悄悄加载一半）", refused)
    try:
        tb.build_model(cfg, 999)
        refused2 = False
    except AssertionError:
        refused2 = True
    check("输入维度与相机个数不符时被拒绝", refused2)

# ---------------------------------------------------------------- F. 训练循环
print("\n== F. 训练循环")
tb.set_seed(7); w1 = [p.clone() for p in tb.build_model(cfg).parameters()]
tb.set_seed(7); w2 = [p.clone() for p in tb.build_model(cfg).parameters()]
check("固定种子：两次初始化的权重完全相同", all(torch.equal(a, b) for a, b in zip(w1, w2)))
l1 = [b[1].sum().item() for _, b in zip(range(3), tb.make_loader(Xtr, Ytr, 256, True, 7))]
l2 = [b[1].sum().item() for _, b in zip(range(3), tb.make_loader(Xtr, Ytr, 256, True, 7))]
l3 = [b[1].sum().item() for _, b in zip(range(3), tb.make_loader(Xtr, Ytr, 256, True, 8))]
check("固定种子：数据顺序可复现；换种子顺序不同", l1 == l2 and l1 != l3)
tb.set_seed(7); ma = tb.build_model(cfg); oa = tb.build_optimizer(cfg, ma); ra = tb.train_step(ma, oa, batches[0], cfg, "cpu")
tb.set_seed(7); mb = tb.build_model(cfg); ob = tb.build_optimizer(cfg, mb); rb = tb.train_step(mb, ob, batches[0], cfg, "cpu")
check("固定种子：第一次更新的损失与梯度范数完全相同（CPU）", ra == rb, f"{ra['loss']:.6f}")
tb.set_seed(7)
mm = tb.build_model(cfg); om = tb.build_optimizer(cfg, mm)
hist = tb.train_loop(mm, om, [batches[0]], cfg, "cpu", 30, log=None)
check("同一批上训练 30 步，损失下降（训练循环有效；这不代表任务成功）", hist[-1]["loss"] < hist[0]["loss"], f"{hist[0]['loss']:.4f} → {hist[-1]['loss']:.4f}")
check("训练过程中所有损失和梯度范数有限", all(np.isfinite([r["loss"], r["grad_norm"]]).all() for r in hist))
vl = tb.make_loader(D["val"]["X"], D["val"]["Y"], 100, False, 7)
mm.train()
for p in mm.parameters():
    p.grad = None
ev = tb.evaluate(mm, vl, cfg, "cpu")
check("evaluate 会把模型切到 eval 模式，并且不产生梯度", (not mm.training) and all(p.grad is None for p in mm.parameters()))
with torch.no_grad():
    one = bp.bc_loss(mm(D["val"]["X"]), D["val"]["Y"], cfg["loss"]["grip_weight"])[0].item()
check("evaluate（小批累加）与整个验证集一次算的损失一致", abs(ev["loss"] - one) < 1e-5 and ev["n"] == len(D["val"]["X"]), f"{ev['loss']:.6f} vs {one:.6f}")

n_fail = results.count(False)
print(f"\n== 汇总：{len(results) - n_fail}/{len(results)} 项通过" + ("" if not n_fail else f"，{n_fail} 项失败"))
sys.exit(1 if n_fail else 0)
