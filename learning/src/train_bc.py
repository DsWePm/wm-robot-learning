"""提供历史行为克隆训练的数据加载、模型构建、优化器、训练步骤及续训接口。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/src/train_bc.py --smoke       # d3-h2 验收：真实单 batch 前向/反向/更新 + 保存/重载比对
    bash scripts/run.sh python ~/Job/learning/src/train_bc.py --steps 200   # 训练循环（d3-h3 起使用，d3-h2 不跑真实训练）

只读训练和验证分区；测试分区不加载。编码器不在这里：视觉特征是 d2-h5 缓存好的冻结特征，当作固定输入读进来。"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bc_policy as bp
import data_windows as dw
import prediction_baselines as pb

ROOT = Path("/home/denni/Job")
LEARN = ROOT / "learning"
CONFIG = LEARN / "configs/bc.yaml"
OUT_DIR = ROOT / "wm-robot-lab/outputs/bc-smoke"
CKPT_KEYS = ("model", "optimizer", "step", "config", "normalizer", "stats_index", "input_dim")


# ------------------------------------------------------------------ 配置与随机种子
def load_config(path=CONFIG):
    """读取 YAML 训练配置，返回参数字典。"""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def set_seed(seed):
    """固定本次训练使用的随机状态。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ------------------------------------------------------------------ 数据
def build_data(cfg, partitions=("train", "val")):
    """读表和冻结特征，算训练统计，返回各分区的 (标准化观测 X, 标准化动作 Y)。

    样本 = 分区里的每一帧 t：输入是这一帧的 (z_t, s_t)，标签是这一帧的动作 a_t（行为克隆不需要下一帧，所以每个 episode 的最后一帧也可以用）。
    """
    d = cfg["data"]
    table = dw.load_table()
    splits = json.loads((ROOT / d["splits"]).read_text(encoding="utf-8"))
    parts = {k: sorted(e for t in splits["tasks"].values() for e in t[k]) for k in ("train", "val", "test")}
    assert not (set(parts["train"]) & set(parts["val"])) and not (set(parts["train"]) & set(parts["test"])) and not (set(parts["val"]) & set(parts["test"]))
    used = sorted({e for p in partitions for e in parts[p]} | set(parts["train"]))               # 测试分区不加载
    Z = np.concatenate([pb.load_feature_rows(table, cam, used, ROOT / d["feature_dir"]) for cam in d["cameras"]], axis=1)   # 与表同行对齐；未加载的行是 NaN
    in_train = np.isin(table.episode, parts["train"])

    ts = json.loads((ROOT / d["train_stats"]).read_text(encoding="utf-8"))
    assert ts["episodes_sha256"] == dw.episodes_digest(parts["train"]), "train_stats.json 不是按当前训练分区算的"
    assert np.allclose(table.state[in_train].mean(0), ts["state"]["mean"], atol=1e-9) and np.allclose(table.action[in_train].std(0), ts["action"]["std"], atol=1e-9)
    normalizer = bp.Normalizer.from_train_stats(Z[in_train].mean(0), Z[in_train].std(0), ts["state"]["mean"], ts["state"]["std"],
                                                ts["action"]["mean"], ts["action"]["std"], d["eps"])

    out = {}
    for p in partitions:
        rows = np.where(np.isin(table.episode, parts[p]))[0]
        obs = torch.as_tensor(np.concatenate([Z[rows], table.state[rows]], axis=1), dtype=torch.float32)
        act = torch.as_tensor(table.action[rows], dtype=torch.float32)
        out[p] = {"X": normalizer.norm_obs(obs), "Y": normalizer.norm_action(act), "rows": rows,
                  "episode": table.episode[rows], "frame": table.frame[rows]}
    stats_index = {"splits": d["splits"], "train_stats": d["train_stats"], "train_episodes_sha256": dw.episodes_digest(parts["train"]),
                   "n_train_frames": int(in_train.sum()), "cameras": list(d["cameras"]),
                   "train_stats_file_sha256": hashlib.sha256((ROOT / d["train_stats"]).read_bytes()).hexdigest()}
    return {"data": out, "normalizer": normalizer, "stats_index": stats_index, "parts": parts}


def make_loader(X, Y, batch_size, shuffle, seed):
    """DataLoader：训练集 shuffle=True 并用固定种子的生成器，保证数据顺序可复现。"""
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(TensorDataset(X, Y), batch_size=batch_size, shuffle=shuffle, generator=g, drop_last=False, num_workers=0)


# ------------------------------------------------------------------ 模型、优化器
def build_model(cfg, input_dim=None):
    """按配置的输入维度和网络宽度构建历史 BC 策略。"""
    m = cfg["model"]
    input_dim = input_dim or m["input_dim"]
    assert input_dim == 512 * len(cfg["data"]["cameras"]) + 8, f"input_dim={input_dim} 与相机个数不符"
    return bp.BCPolicy(input_dim, m["hidden"], m["n_hidden_layers"], m["action_dim"])


def build_optimizer(cfg, model):
    """按训练配置构造优化器，保持续训所需的参数分组。"""
    o = cfg["optim"]
    assert o["name"] == "adamw"
    return torch.optim.AdamW(model.parameters(), lr=o["lr"], weight_decay=o["weight_decay"])


# ------------------------------------------------------------------ 训练与评估
def train_step(model, opt, batch, cfg, device):
    """一次更新：前向 → 损失 → 反向 → 梯度裁剪（记录裁剪前的范数）→ 参数更新。返回标量字典。"""
    model.train()
    x, y = (t.to(device) for t in batch)
    loss, parts = bp.bc_loss(model(x), y, cfg["loss"]["grip_weight"])
    opt.zero_grad(set_to_none=True)
    loss.backward()
    clip = cfg["optim"]["grad_clip"]
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip if clip else float("inf"))
    opt.step()
    return {"loss": float(loss.detach()), "loss_cont": float(parts["loss_cont"]), "loss_grip": float(parts["loss_grip"]), "grad_norm": float(grad_norm)}


@torch.no_grad()
def evaluate(model, loader, cfg, device):
    """在整个 loader 上算平均损失（按样本数加权）；eval 模式、不记录梯度。"""
    model.eval()
    tot, n = {"loss": 0.0, "loss_cont": 0.0, "loss_grip": 0.0}, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss, parts = bp.bc_loss(model(x), y, cfg["loss"]["grip_weight"])
        b = x.shape[0]
        tot["loss"] += float(loss) * b
        tot["loss_cont"] += float(parts["loss_cont"]) * b
        tot["loss_grip"] += float(parts["loss_grip"]) * b
        n += b
    return {k: v / n for k, v in tot.items()} | {"n": n}


def train_loop(model, opt, loader, cfg, device, steps, step0=0, val_loader=None, eval_every=None, log=print):
    """简单的按"更新次数"计的训练循环；loader 取完一遍就从头再来。返回历史记录列表。"""
    history, it, step = [], iter(loader), step0
    while step < step0 + steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        rec = train_step(model, opt, batch, cfg, device)
        step += 1
        rec = {"step": step, **rec}
        if val_loader is not None and eval_every and step % eval_every == 0:
            rec |= {f"val_{k}": v for k, v in evaluate(model, val_loader, cfg, device).items() if k != "n"}
        history.append(rec)
        if log and (step % max(1, (eval_every or 50)) == 0):
            log("  " + "  ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
    return history


# 权重保存与恢复。
def save_checkpoint(path, model, opt, step, cfg, normalizer, stats_index):
    """保存：权重、优化器状态（Adam 的动量等，续训要用）、更新步数、实际生效的配置、标准化参数、统计索引。"""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": int(step), "config": cfg,
                "normalizer": normalizer.state_dict(), "stats_index": stats_index, "input_dim": int(model.input_dim),
                "torch_version": str(torch.__version__)}, path)         # 注意 str(...)：torch.__version__ 是 str 的子类，weights_only 加载会拒绝它


def load_checkpoint(path, device="cpu"):
    """加载 checkpoint，返回 (model, optimizer, normalizer, step, ckpt)。用 weights_only=True 只允许张量和基础类型，更安全。"""
    ckpt = torch.load(path, map_location=device, weights_only=True)
    missing = [k for k in CKPT_KEYS if k not in ckpt]
    assert not missing, f"checkpoint 缺少字段 {missing}"
    cfg = ckpt["config"]
    model = build_model(cfg, ckpt["input_dim"]).to(device)
    model.load_state_dict(ckpt["model"])
    opt = build_optimizer(cfg, model)
    opt.load_state_dict(ckpt["optimizer"])
    return model, opt, bp.Normalizer.from_state_dict(ckpt["normalizer"]), ckpt["step"], ckpt


# ------------------------------------------------------------------ d3-h2 验收：真实单 batch
def smoke(cfg, device, out_dir=OUT_DIR):
    """用少量合成样本检查 BC 前向、反向和保存加载接口。"""
    set_seed(cfg["seed"])
    t0 = time.perf_counter()
    bundle = build_data(cfg)
    print(f"数据：训练 {len(bundle['data']['train']['X'])} 帧、验证 {len(bundle['data']['val']['X'])} 帧，观测 {bundle['data']['train']['X'].shape[1]} 维，读取用时 {time.perf_counter() - t0:.1f}s")
    train = bundle["data"]["train"]
    loader = make_loader(train["X"], train["Y"], cfg["train"]["batch_size"], True, cfg["seed"])
    model = build_model(cfg).to(device)
    opt = build_optimizer(cfg, model)
    n_params = sum(p.numel() for p in model.parameters())
    x, y = next(iter(loader))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        pred0 = model.eval()(x.to(device))
    print(f"前向：输入 {tuple(x.shape)} → 输出 {tuple(pred0.shape)}；参数 {n_params} 个")
    rec = train_step(model, opt, (x, y), cfg, device)
    changed = sum(not torch.equal(before[k].to(device), v) for k, v in model.state_dict().items())
    peak = torch.cuda.max_memory_allocated() / 1e6 if device == "cuda" else None
    print(f"一次更新：loss={rec['loss']:.4f}（连续 {rec['loss_cont']:.4f}，夹爪 {rec['loss_grip']:.4f}），梯度范数（裁剪前）{rec['grad_norm']:.3f}；"
          f"{changed}/{len(before)} 组参数张量发生了变化" + (f"；峰值显存 {peak:.1f} MB" if peak is not None else ""))
    path = Path(out_dir) / "ckpt.pt"
    save_checkpoint(path, model, opt, 1, cfg, bundle["normalizer"], bundle["stats_index"])
    model2, opt2, norm2, step2, _ = load_checkpoint(path, device)
    model.eval()
    with torch.no_grad():
        pa, pb_ = model(x.to(device)), model2.eval()(x.to(device))
    diff = (pa - pb_).abs().max().item()
    print(f"重载：step={step2}；同样的输入，加载前后预测最大差 {diff:.2e}")
    summary = {"n_params": n_params, "batch": list(x.shape), "peak_vram_mb": peak, "reload_max_diff": diff, "first_step": rec, "device": device,
               "stats_index": bundle["stats_index"]}
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("已写出", Path(out_dir) / "ckpt.pt", "和 summary.json")
    return summary


def main():
    """读取命令行配置，执行历史 BC 接口的检查或训练入口。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="d3-h2 验收：真实单 batch 前向/反向/更新、保存与重载")
    ap.add_argument("--steps", type=int, default=0, help="训练的更新次数（d3-h3 起使用）")
    ap.add_argument("--config", default=str(CONFIG))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(OUT_DIR))
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.smoke:
        smoke(cfg, a.device, a.out)
        return
    if a.steps > 0:
        set_seed(cfg["seed"])
        bundle = build_data(cfg)
        d = bundle["data"]
        loader = make_loader(d["train"]["X"], d["train"]["Y"], cfg["train"]["batch_size"], True, cfg["seed"])
        val_loader = make_loader(d["val"]["X"], d["val"]["Y"], 1024, False, cfg["seed"])
        model = build_model(cfg).to(a.device)
        opt = build_optimizer(cfg, model)
        hist = train_loop(model, opt, loader, cfg, a.device, a.steps, 0, val_loader, cfg["train"]["eval_every"])
        save_checkpoint(Path(a.out) / "last.pt", model, opt, a.steps, cfg, bundle["normalizer"], bundle["stats_index"])
        print("已保存", Path(a.out) / "last.pt", "；最后一次更新", hist[-1])
        return
    ap.print_help()


if __name__ == "__main__":
    main()
