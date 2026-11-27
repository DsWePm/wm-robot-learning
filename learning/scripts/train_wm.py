"""复现历史 WM v1 的教师强制训练、各变体和验证早停流程。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/train_wm.py --variant mse --seed 0
    bash scripts/run.sh python ~/Job/learning/scripts/train_wm.py --variant mse --seed 0 --max-steps 200   # 冒烟

变体（configs/wm-v1.yaml 的 variants）：mse（主模型）、delta（W2 对照：预测变化量）、diffusion（W6：画面特征用扩散）、
demo_only（只用示教重放训练，回答“分支数据有没有用”）。
早停：每 eval_every 步在固定的验证窗口上算损失（同类数据：demo_only 只用验证示教）。**按动力学损失（画面 + 状态）早停、选权重**，
连续 patience 次没变好就停（实现决定：意图头在示教少的情况下先过拟合，按总损失早停留下的权重，画面误差只和“复制当前帧”差不多，
见 logbook）；另外单独存一份意图验证损失最好时的权重（*_intentbest.pt），用来量化意图头为此付出的代价。
输出：wm-robot-lab/outputs/wm-v1/ckpt/<变体>_seed<种子>.pt（权重、配置、标准化参数、最好的验证损失）、curves/<变体>_seed<种子>.csv。

暂停与续训：监视网页按“立即暂停”（或对进程发 SIGTERM）后，每 25 步检查一次，把续训需要的全部东西存到
outputs/wm-v1/resume/<名字>.pt（当前权重、AdamW 的动量、学习率进度、混合精度的缩放因子、三个随机数发生器的状态、
早停计数、最好的两份权重、曲线、已用时间），以退出码 75 退出。下次用同样的参数启动会自动从那一步接着训，
结果与不暂停时一致（见 check_wm_resume.py）；正常训完后删掉续训文件。"""
import argparse
import copy
import csv
import json
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, "/home/denni/Job/learning/src")
import wm_data as wd
import world_model as wmm
from run_monitor import PAUSE_EXIT, RunLogger, pause_requested

ROOT = Path("/home/denni/Job")
CFG = ROOT / "learning/configs/wm-v1.yaml"
OUT = ROOT / "wm-robot-lab/outputs/wm-v1"
PAUSE_CHECK_EVERY = 25                                                                  # 每多少步看一次有没有暂停请求（约 1 秒）
STOP = {"signal": False}                                                                # 收到 SIGTERM：当作“立即暂停”


def merge(a, b):
    """递归合并基础配置与变体覆盖项，返回独立副本。"""
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_cfg(variant):
    """读取历史 WM 配置并应用指定变体的覆盖参数。"""
    raw = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    return merge({k: raw[k] for k in ("model", "data", "train", "eval")}, raw["variants"][variant])


def build_model(cfg, norm):
    """按历史配置构造世界模型及可选的位置读出探针。"""
    m = cfg["model"]
    model = wmm.WorldModel(d=m["d"], layers=m["layers"], heads=m["heads"], dropout=m["dropout"], max_steps=cfg["data"]["T"],
                           img_head=m["img_head"], target=m["target"])
    model.delta_scale.fill_(norm.delta_scale)
    return model


@torch.no_grad()
def evaluate(model, sampler, vidx, cfg, bs=64):
    """用固定随机流评估历史模型的验证损失和动作识别指标。"""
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
    """组织本文件执行流程：复现历史 WM v1 的教师强制训练、各变体和验证早停流程。"""
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="mse")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=0, help="覆盖配置（冒烟用）")
    ap.add_argument("--tag", default="", help="输出文件名后缀（冒烟用，避免覆盖）")
    ap.add_argument("--pause-at", type=int, default=0, help="测试用：训到这一步就当作收到暂停请求")
    ap.add_argument("--out", default="", help="测试用：换一个输出目录")
    ap.add_argument("--deterministic", action="store_true", help="测试用：只用确定性的 GPU 算法（慢一些），同样的训练跑两次逐位相同")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = Path(a.out)
    if a.deterministic:
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")                    # cuBLAS 的确定性要求，必须在第一次用 GPU 之前设
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    signal.signal(signal.SIGTERM, lambda *_: STOP.update(signal=True))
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
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / tc["warmup"]) *
                                              (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / tc["max_steps"])))))
    scaler = torch.amp.GradScaler("cuda", enabled=tc["amp"])
    g = np.random.default_rng(a.seed)
    res_path = OUT / "resume" / f"{name}.pt"
    start_step, state, elapsed = 0, {}, 0.0
    if res_path.exists():                                                               # 上次暂停过：从那一步接着训
        rs = torch.load(res_path, map_location=dev, weights_only=False)
        if rs["cfg"] != cfg:
            raise SystemExit(f"续训文件里的配置和现在的不一样，不能接着训：{res_path}（确定要从头训就删掉它）")
        model.load_state_dict(rs["model"]); opt.load_state_dict(rs["opt"])
        sched.load_state_dict(rs["sched"]); scaler.load_state_dict(rs["scaler"])
        g.bit_generator.state = rs["np_rng"]
        torch.set_rng_state(rs["torch_rng"].cpu()); torch.cuda.set_rng_state(rs["cuda_rng"].cpu())
        start_step, state, elapsed = rs["step"], rs["loop"], rs["elapsed"]
        print(f"从第 {start_step} 步接着训（暂停前已训 {elapsed / 60:.1f} 分钟）", flush=True)
    mon = RunLogger(f"wm-v1/{name}", total=tc["max_steps"], unit="步", group="wm-v1", resume=start_step > 0,
                    elapsed=elapsed, current=start_step,
                    meta={"variant": a.variant, "seed": a.seed, "params_M": round(n_par / 1e6, 2), "train_windows": len(tr),
                          "val_windows_eval": len(vidx), "eval_every": tc["eval_every"], "patience": tc["patience"],
                          "early_stop_on": "val/dyn = val/img + val/state", "copy_baseline_val_img": round(copy_img, 4),
                          **({"resumed_from_step": start_step} if start_step else {})})
    t0 = time.perf_counter() - elapsed                                                  # 暂停期间不计时
    try:
        step, paused = train_loop(model, tr, va, vidx, cfg, opt, sched, scaler, g, mon, copy_img, t0, state, start_step, a.pause_at)
        if paused:
            save_resume(res_path, cfg, model, opt, sched, scaler, g, step, state, time.perf_counter() - t0)
    except BaseException:
        mon.finish("failed")
        raise
    if paused:
        mon.finish("paused", summary={"paused_at_step": step})
        print(f"已暂停：第 {step} 步，续训文件 {res_path}", flush=True)
        sys.exit(PAUSE_EXIT)
    best, best_state, best_step, bad, curve = state["best"], state["best_state"], state["best_step"], state["bad"], state["curve"]
    best_int, best_int_state, best_int_step = state["best_int"], state["best_int_state"], state["best_int_step"]
    mon.finish("early_stopped" if bad >= tc["patience"] else "done",
               summary={"best_step": best_step, "best_val_dyn": round(best, 5), "best_intent_step": best_int_step, "steps_run": step})
    save_outputs(a, cfg, norm, n_par, t0, step, best, best_state, best_step, best_int, best_int_state, best_int_step, curve, name)
    res_path.unlink(missing_ok=True)                                                    # 训完了，续训文件没用了


def save_resume(path, cfg, model, opt, sched, scaler, g, step, loop, elapsed):
    """续训需要的全部状态。少存任何一样，接着训都会和不暂停时不一样（见 logbook 的说明）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({"cfg": cfg, "step": step, "elapsed": elapsed,
                "model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                "np_rng": g.bit_generator.state, "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
                "loop": loop}, tmp)
    tmp.replace(path)                                                                   # 先写临时文件再改名：存到一半被打断也不会留下坏文件


def copy_baseline(va, vidx, bs=64):
    """计算复制当前帧作为未来预测的验证误差，作为历史模型参照。"""
    tot, n = 0.0, 0
    for i in range(0, len(vidx), bs):
        b = va.batch(vidx[i:i + bs])
        tm = b["trans_mask"][:, :-1]
        e = ((b["feats"][:, 1:] - b["feats"][:, :-1]) ** 2).mean((-1, -2))
        tot += float(e[tm].sum()); n += int(tm.sum())
    return tot / n


def train_loop(model, tr, va, vidx, cfg, opt, sched, scaler, g, mon, copy_img, t0, state, start_step=0, pause_at=0):
    """返回 (训到的步数, 是否因暂停而停)。state 进来时是续训的循环状态（新训练是空的），出去时是最新的循环状态。"""
    tc = cfg["train"]
    best, best_state, best_step, bad, curve = float("inf"), None, 0, 0, []
    best_int, best_int_state, best_int_step = float("inf"), None, 0
    tr_acc = {"total": 0.0, "img": 0.0, "state": 0.0, "intent": 0.0}
    if state:
        best, best_state, best_step, bad, curve = state["best"], state["best_state"], state["best_step"], state["bad"], state["curve"]
        best_int, best_int_state, best_int_step, tr_acc = state["best_int"], state["best_int_state"], state["best_int_step"], state["tr_acc"]
        print(f"  续训状态：早停计数 {bad}/{tc['patience']}，动力学最好在第 {best_step} 步，意图最好在第 {best_int_step} 步，"
              f"已有 {len(curve)} 个验证点", flush=True)
    t_last, s_last = time.perf_counter(), start_step
    paused, step = False, start_step
    for step in range(start_step + 1, tc["max_steps"] + 1):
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
        if step < tc["max_steps"] and (step == pause_at or (step % PAUSE_CHECK_EVERY == 0 and (STOP["signal"] or pause_requested() == "now"))):
            paused = True
            break
    state.update(best=best, best_state=best_state, best_step=best_step, bad=bad, curve=curve,
                 best_int=best_int, best_int_state=best_int_state, best_int_step=best_int_step, tr_acc=tr_acc)
    return step, paused


def save_outputs(a, cfg, norm, n_par, t0, step, best, best_state, best_step, best_int, best_int_state, best_int_step, curve, name):
    """保存历史权重、曲线和训练状态，保持既有实验产物格式。"""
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
