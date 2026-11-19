"""训练 WM 第一版（教师强制，W8）。

    cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/train_wm.py --variant mse --seed 0
    bash scripts/run.sh python ~/Job/learning/scripts/train_wm.py --variant mse --seed 0 --max-steps 200   # 冒烟

变体（configs/wm-v1.yaml 的 variants）：mse（主模型）、delta（W2 对照：预测变化量）、diffusion（W6：画面特征用扩散）、
demo_only（只用示教重放训练，回答“分支数据有没有用”）。
早停：每 eval_every 步在固定的验证窗口上算损失（同类数据：demo_only 只用验证示教）。**按动力学损失（画面 + 状态）早停、选权重**，
连续 patience 次没变好就停（实现决定：意图头在示教少的情况下先过拟合，按总损失早停会让动力学停在比“复制当前帧”还差的地方，
见 logbook）；另外单独存一份意图验证损失最好时的权重（*_intentbest.pt），用来量化意图头为此付出的代价。
输出：wm-robot-lab/outputs/wm-v1/ckpt/<变体>_seed<种子>.pt（权重、配置、标准化参数、最好的验证损失）、curves/<变体>_seed<种子>.csv。
"""
import argparse
import copy
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, "/home/denni/Job/learning/src")
import wm_data as wd
import world_model as wmm
from run_monitor import RunLogger

ROOT = Path("/home/denni/Job")
CFG = ROOT / "learning/configs/wm-v1.yaml"
OUT = ROOT / "wm-robot-lab/outputs/wm-v1"


def merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_cfg(variant):
    raw = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    return merge({k: raw[k] for k in ("model", "data", "train", "eval")}, raw["variants"][variant])


def build_model(cfg, norm):
    m = cfg["model"]
    model = wmm.WorldModel(d=m["d"], layers=m["layers"], heads=m["heads"], dropout=m["dropout"], max_steps=cfg["data"]["T"],
                           img_head=m["img_head"], target=m["target"])
    model.delta_scale.fill_(norm.delta_scale)
    return model


@torch.no_grad()
def evaluate(model, sampler, vidx, cfg, bs=64):
    model.eval()
    gen = torch.Generator(device=sampler.dev).manual_seed(1234)                       # 扩散的验证损失用固定噪声，早停不被噪声左右
    tot = {"total": 0.0, "img": 0.0, "state": 0.0, "intent": 0.0}
    n = 0
    for i in range(0, len(vidx), bs):
        b = sampler.batch(vidx[i:i + bs])
        with torch.autocast("cuda", dtype=torch.float16, enabled=cfg["train"]["amp"]):
            loss, parts = model.loss(b, cfg["train"]["lam"], gen)
        w = len(vidx[i:i + bs])
        tot["total"] += float(loss) * w
        for k, v in parts.items():
            tot[k] += float(v) * w
        n += w
    model.train()
    return {k: v / n for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="mse")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="覆盖配置（冒烟用）")
    ap.add_argument("--tag", default="", help="输出文件名后缀（冒烟用，避免覆盖）")
    a = ap.parse_args()
    cfg = load_cfg(a.variant)
    tc = cfg["train"]
    if a.max_steps:
        tc["max_steps"], tc["eval_every"] = a.max_steps, max(50, a.max_steps // 4)
    dev = "cuda"
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    store, idx = wd.load_store()
    norm = wd.make_normalizer(store, idx)
    kinds = tuple(cfg["data"]["kinds"])
    T, H = cfg["data"]["T"], cfg["data"]["H"]
    tr = wd.WindowSampler(store, wd.build_sequences(idx, {"train"}, kinds), norm, T, H, dev)
    va = wd.WindowSampler(store, wd.build_sequences(idx, {"val"}, kinds), norm, T, H, dev)
    rng = np.random.default_rng(0)
    vidx = np.sort(rng.choice(len(va), size=min(tc["val_windows"], len(va)), replace=False))
    model = build_model(cfg, norm).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"变体 {a.variant} 种子 {a.seed}：参数 {n_par / 1e6:.2f} M；训练窗口 {len(tr)}、验证窗口 {len(va)}（评估用 {len(vidx)}）", flush=True)
    name = f"{a.variant}_seed{a.seed}{a.tag}"
    copy_img = copy_baseline(va, vidx)                                                  # 参照线：“复制当前帧”的一步画面误差
    mon = RunLogger(f"wm-v1/{name}", total=tc["max_steps"], unit="步", group="wm-v1",
                    meta={"variant": a.variant, "seed": a.seed, "params_M": round(n_par / 1e6, 2), "train_windows": len(tr),
                          "val_windows_eval": len(vidx), "eval_every": tc["eval_every"], "patience": tc["patience"],
                          "early_stop_on": "val/dyn = val/img + val/state", "copy_baseline_val_img": round(copy_img, 4)})
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / tc["warmup"]) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / tc["max_steps"])))))
    scaler = torch.amp.GradScaler("cuda", enabled=tc["amp"])
    g = np.random.default_rng(a.seed)
    t0 = time.perf_counter()
    state = {}
    try:
        step = train_loop(model, tr, va, vidx, cfg, opt, sched, scaler, g, mon, copy_img, t0, state)
    except BaseException:
        mon.finish("failed")
        raise
    best, best_state, best_step, bad, curve = state["best"], state["best_state"], state["best_step"], state["bad"], state["curve"]
    best_int, best_int_state, best_int_step = state["best_int"], state["best_int_state"], state["best_int_step"]
    mon.finish("early_stopped" if bad >= tc["patience"] else "done",
               summary={"best_step": best_step, "best_val_dyn": round(best, 5), "best_intent_step": best_int_step, "steps_run": step})
    save_outputs(a, cfg, norm, n_par, t0, step, best, best_state, best_step, best_int, best_int_state, best_int_step, curve, name)


def copy_baseline(va, vidx, bs=64):
    tot, n = 0.0, 0
    for i in range(0, len(vidx), bs):
        b = va.batch(vidx[i:i + bs])
        tm = b["trans_mask"][:, :-1]
        e = ((b["feats"][:, 1:] - b["feats"][:, :-1]) ** 2).mean((-1, -2))
        tot += float(e[tm].sum()); n += int(tm.sum())
    return tot / n


def train_loop(model, tr, va, vidx, cfg, opt, sched, scaler, g, mon, copy_img, t0, state):
    tc = cfg["train"]
    best, best_state, best_step, bad, curve = float("inf"), None, 0, 0, []
    best_int, best_int_state, best_int_step = float("inf"), None, 0
    tr_acc = {"total": 0.0, "img": 0.0, "state": 0.0, "intent": 0.0}
    t_last, s_last = time.perf_counter(), 0
    for step in range(1, tc["max_steps"] + 1):
        mon.progress(step)
        b = tr.batch(g.integers(0, len(tr), tc["batch"]))
        with torch.autocast("cuda", dtype=torch.float16, enabled=tc["amp"]):
            loss, parts = model.loss(b, tc["lam"])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
        scaler.step(opt); scaler.update(); sched.step()
        tr_acc["total"] += float(loss.detach())
        for k_, v_ in parts.items():
            tr_acc[k_] += float(v_)
        if step % tc["eval_every"] == 0:
            v = evaluate(model, va, vidx, cfg)
            row = {"step": step, **{f"train_{k}": x / tc["eval_every"] for k, x in tr_acc.items()}, **{f"val_{k}": x for k, x in v.items()},
                   "lr": sched.get_last_lr()[0], "minutes": (time.perf_counter() - t0) / 60}
            curve.append(row)
            tr_acc = {k: 0.0 for k in tr_acc}
            dyn = v["img"] + v["state"]
            if dyn < best:
                best, best_step, bad = dyn, step, 0
                best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            else:
                bad += 1
            if v["intent"] < best_int:
                best_int, best_int_step = v["intent"], step
                best_int_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
            print(f"  步 {step}：训练 {row['train_total']:.4f}（画面 {row['train_img']:.4f} 状态 {row['train_state']:.4f} 意图 {row['train_intent']:.4f}）"
                  f" 验证 {v['total']:.4f}（{v['img']:.4f} / {v['state']:.4f} / {v['intent']:.4f}）{'*' if bad == 0 else ''}"
                  f"  {row['minutes']:.1f} 分", flush=True)
            now = time.perf_counter()
            mon.update_meta(best_step=best_step, best_val_dyn=round(best, 5), best_intent_step=best_int_step,
                            no_improve=f"{bad}/{tc['patience']}")
            mon.log(step, {**{f"train/{k[6:]}": x for k, x in row.items() if k.startswith("train_")},
                           **{f"val/{k}": x for k, x in v.items()}, "val/dyn": dyn, "copy/img": copy_img,
                           "lr": row["lr"], "steps_per_sec": (step - s_last) / (now - t_last)},
                    note=("动力学验证损失创新低" if bad == 0 else f"连续 {bad} 次没变好"))
            t_last, s_last = now, step
            if bad >= tc["patience"]:
                print(f"  早停：最好在第 {best_step} 步", flush=True)
                break
    state.update(best=best, best_state=best_state, best_step=best_step, bad=bad, curve=curve,
                 best_int=best_int, best_int_state=best_int_state, best_int_step=best_int_step)
    return step


def save_outputs(a, cfg, norm, n_par, t0, step, best, best_state, best_step, best_int, best_int_state, best_int_step, curve, name):
    (OUT / "ckpt").mkdir(parents=True, exist_ok=True); (OUT / "curves").mkdir(parents=True, exist_ok=True)
    meta = {"cfg": cfg, "variant": a.variant, "seed": a.seed, "norm": norm.state_dict(), "steps_run": step, "params": n_par,
            "minutes": (time.perf_counter() - t0) / 60, "best_val": best, "best_step": best_step,
            "best_intent_val": best_int, "best_intent_step": best_int_step,
            "val_at_best": next(r for r in curve if r["step"] == best_step)}
    torch.save({"state_dict": best_state, **meta}, OUT / "ckpt" / f"{name}.pt")
    torch.save({"state_dict": best_int_state, **meta}, OUT / "ckpt" / f"{name}_intentbest.pt")
    with open(OUT / "curves" / f"{name}.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(curve[0]), lineterminator="\n"); w.writeheader(); w.writerows(curve)
    print(json.dumps({"variant": a.variant, "seed": a.seed, "best_val_dyn": best, "best_step": best_step, "best_intent_val": best_int,
                      "best_intent_step": best_int_step, "steps_run": step,
                      "minutes": round((time.perf_counter() - t0) / 60, 1), "peak_vram_mb": round(torch.cuda.max_memory_allocated() / 1e6)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
