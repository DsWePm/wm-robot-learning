"""检查历史扩散采样器在不同噪声起点的重建误差，定位接近纯噪声时的采样退化。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/check_diffusion_sampler.py

用验证分区 128 个窗口、diffusion_seed0 的 ckpt，走评估用的同一条路（WorldModel.img_from_cond，默认起点）：
  1. 一步预测的单次采样误差 < 2 × 复制当前帧的误差（修好后约 1.5 倍；坏的时候约 1 万倍）；
  2. 自检：把起点强行设回 1.0，误差必须 > 10 × 复制当前帧，说明这个检查确实分得开好坏。
WM_SRC_DIR 环境变量可指向另一份 src（改坏版本测试用）。"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/scripts")
sys.path.insert(0, os.environ.get("WM_SRC_DIR", "/home/denni/Job/learning/src"))
import wm_data as wd
import world_model
from eval_wm import load


def one_step_err(m, samp, sel, tmax=None):
    """在指定扩散噪声起点下计算单步重建与复制基线误差。"""
    err = copy = 0.0
    n = 0
    with torch.no_grad():
        for i in range(0, len(sel), 64):
            b = samp.batch(sel[i:i + 64])
            tm = b["trans_mask"][:, :-1]
            h = m.encode(b["feats"], b["states"], b["actions"], b["task"])
            cond = m.heads(h, b["states"].shape[1])[1]
            g = torch.Generator(device="cuda").manual_seed(0)
            pred = m.img_from_cond(cond[:, :-1], b["feats"][:, :-1], 10, g, tmax)
            x0 = b["feats"][:, 1:]
            k = int(tm.sum())
            err += float(((pred - x0) ** 2).mean((-1, -2))[tm].mean()) * k
            copy += float(((b["feats"][:, :-1] - x0) ** 2).mean((-1, -2))[tm].mean()) * k
            n += k
    return err / n, copy / n


def main():
    """组织本文件执行流程：检查历史扩散采样器在不同噪声起点的重建误差，定位接近纯噪声时的采样退化。"""
    print("world_model 来自", world_model.__file__, "；默认起点 DIFF_TMAX =", world_model.DIFF_TMAX)
    store, idx = wd.load_store()
    m, norm, _ = load("diffusion_seed0", "cuda")
    samp = wd.WindowSampler(store, wd.build_sequences(idx, {"val"}, ("replay", "bc_prefix", "branch")), norm, 24, 8, "cuda")
    sel = np.random.default_rng(1).permutation(len(samp.windows))[:128]
    ok = True
    e, c = one_step_err(m, samp, sel)
    good = e < 2 * c
    print(f"{'通过' if good else '不通过'}  默认起点：单次采样一步误差 {e:.4f}，复制当前帧 {c:.4f}（要求 < {2 * c:.4f}）")
    ok &= good
    e1, _ = one_step_err(m, samp, sel, tmax=1.0)
    sep = e1 > 10 * c
    print(f"{'通过' if sep else '不通过'}  自检：起点设回 1.0 时误差 {e1:.1f}（要求 > {10 * c:.4f}，说明检查分得开）")
    ok &= sep
    print("全部通过" if ok else "有不通过的项")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
