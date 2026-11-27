"""在验证集上分析历史扩散采样的噪声起点，输出不同设置的误差对照。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ~/Job/learning/scripts/sweep_diffusion_tmax.py

起因：采样器最初从 t = 1 起步，那里 ᾱ 被截到 1e-5，由预测的噪声反推干净画面 x0 = (x − √(1−ᾱ)·ε̂)/√ᾱ
会把 ε̂ 的小误差放大约 300 倍，测试评估的一步误差约 400（复制当前帧 0.06）。
做法：512 个验证窗口里的全部转移，教师强制的一步预测；每个 t_max 用 4 个起始噪声各采样一次，记
  单次采样误差、4 次平均后的误差、样本的离散程度（各样本与其平均的均方差）；对照“复制当前帧”和 mse_seed0。
输出：learning/reports/wm-v1/diffusion_tmax_val.json；选单次采样误差最小的 t_max（3 个种子取平均）。"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/denni/Job/learning/src")
sys.path.insert(0, "/home/denni/Job/learning/scripts")
import wm_data as wd
from eval_wm import load

DEV = "cuda"
SEEDS = (0, 1, 2)
TMAX = (1.0, 0.99, 0.98, 0.95, 0.9, 0.85, 0.8)
N_NOISE = 4
OUT = Path("/home/denni/Job/learning/reports/wm-v1/diffusion_tmax_val.json")


def main():
    """组织本文件执行流程：在验证集上分析历史扩散采样的噪声起点，输出不同设置的误差对照。"""
    store, idx = wd.load_store()
    ref, norm, ck = load("mse_seed0", DEV)
    models = {s: load(f"diffusion_seed{s}", DEV)[0] for s in SEEDS}
    steps = ck["cfg"]["eval"]["diff_steps"]
    seqs = wd.build_sequences(idx, {"val"}, ("replay", "bc_prefix", "branch"))
    samp = wd.WindowSampler(store, seqs, norm, 24, 8, DEV)
    sel = np.random.default_rng(0).permutation(len(samp.windows))[:512]
    acc = {s: {t: np.zeros(3) for t in TMAX} for s in SEEDS}
    copy = mse_ref = 0.0
    n = 0
    with torch.no_grad():
        for i in range(0, len(sel), 64):
            b = samp.batch(sel[i:i + 64])
            tm = b["trans_mask"][:, :-1]
            x0 = b["feats"][:, 1:][tm]
            cnt = x0.shape[0]
            copy += float(((b["feats"][:, :-1][tm] - x0) ** 2).mean()) * cnt
            h = ref.encode(b["feats"], b["states"], b["actions"], b["task"])
            mse_ref += float(((ref.img_from_cond(ref.heads(h, b["states"].shape[1])[1][:, :-1][tm], None) - x0) ** 2).mean()) * cnt
            for s, m in models.items():
                h = m.encode(b["feats"], b["states"], b["actions"], b["task"])
                c = m.heads(h, b["states"].shape[1])[1][:, :-1][tm]                     # (转移数,16,2d)
                for t in TMAX:
                    S = torch.stack([m.denoiser.sample(c, steps, torch.Generator(device=DEV).manual_seed(r), t) for r in range(N_NOISE)])
                    acc[s][t] += cnt * np.array([float(((S - x0) ** 2).mean()), float(((S.mean(0) - x0) ** 2).mean()),
                                                 float(((S - S.mean(0)) ** 2).mean())])
            n += cnt
    table = {str(t): {f"seed{s}": dict(zip(("single", f"mean_of_{N_NOISE}", "spread"), (acc[s][t] / n).round(4).tolist())) for s in SEEDS}
             for t in TMAX}
    avg_single = {t: float(np.mean([acc[s][t][0] / n for s in SEEDS])) for t in TMAX}
    best = min(TMAX, key=avg_single.get)
    out = {"split": "val", "n_windows": len(sel), "n_transitions": n, "diff_steps": steps, "n_noise": N_NOISE,
           "copy_img": round(copy / n, 4), "mse_seed0_img": round(mse_ref / n, 4), "by_tmax": table,
           "avg_single_by_tmax": {str(t): round(v, 4) for t, v in avg_single.items()}, "best_tmax": best}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"验证分区 {n} 个转移；复制当前帧 {out['copy_img']}；mse_seed0 {out['mse_seed0_img']}")
    for t in TMAX:
        print(f"  t_max={t:<5} 单次采样误差（3 种子平均）{avg_single[t]:10.4f}")
    print("最好的 t_max：", best)


if __name__ == "__main__":
    main()
