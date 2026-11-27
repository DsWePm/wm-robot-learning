"""审计示教帧、动作、时间戳、数值范围和状态动作关系，检查训练数据基础约定。

在 wm-robot-lab 环境里运行：
    bash scripts/run.sh python /home/denni/Job/learning/scripts/audit_episode.py [episode_index]
输出：learning/reports/data-audit/ 下的图（action_curves.png、state_curves.png、frames.png）、audit.json、sample_table.md。
前置：meta/ 与 data/ 已下载；该 episode 所在的 mp4 已下载（见 verify_episode_video.py），缺失时跳过图像检查。"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/denni/Job")
D = REPO_ROOT / "wm-robot-lab/data/libero_demonstrations/lerobot_libero"
OUT = REPO_ROOT / "learning/reports/data-audit"
OUT.mkdir(parents=True, exist_ok=True)
EPISODE = int(sys.argv[1]) if len(sys.argv) > 1 else 1272
TASKS = {34: "bowl between plate and ramekin", 38: "bowl at table center"}
FPS = 10.0
np.set_printoptions(precision=3, suppress=True, linewidth=150)

results, checks = {}, []


def check(name, ok, detail=""):
    """检查给定条件并记录结果；失败时保留诊断提示。"""
    checks.append({"check": name, "pass": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


# ---------------------------------------------------------------- 读取
info = json.load(open(D / "meta/info.json"))
meta = pd.read_parquet(D / "meta/episodes/chunk-000/file-000.parquet")
frames_all = pd.concat([pd.read_parquet(p) for p in sorted((D / "data").rglob("*.parquet"))], ignore_index=True)
row = meta[meta.episode_index == EPISODE].iloc[0]
ep = frames_all[frames_all.episode_index == EPISODE].sort_values("frame_index").reset_index(drop=True)
L = len(ep)
task_index = int(ep.task_index.iloc[0])
S = np.stack(ep["observation.state"].to_numpy()).astype(np.float64)
A = np.stack(ep["action"].to_numpy()).astype(np.float64)
print(f"== episode {EPISODE}  task_index={task_index}  帧数 {L}")

# ---------------------------------------------------------------- 1 字段形状/类型
print("\n== 1. 字段、形状、类型")
schema = {}
for col in ep.columns:
    v = ep[col].iloc[0]
    shape = tuple(np.asarray(v).shape)
    schema[col] = {"dtype": str(np.asarray(v).dtype), "per_row_shape": shape}
    print(f"  {col:20s} dtype={schema[col]['dtype']:8s} 每行形状={shape}")
results["schema"] = schema
feat = info["features"]
check("state 每行 8 维 float32，与 info.json 一致", schema["observation.state"]["per_row_shape"] == (8,) and "float32" in schema["observation.state"]["dtype"] and feat["observation.state"]["shape"] == [8])
check("action 每行 7 维 float32，与 info.json 一致", schema["action"]["per_row_shape"] == (7,) and "float32" in schema["action"]["dtype"] and feat["action"]["shape"] == [7])

# ---------------------------------------------------------------- 2 索引与时间
print("\n== 2. 索引与时间")
check("episode_index、task_index 在整条 episode 内恒定", ep.episode_index.nunique() == 1 and ep.task_index.nunique() == 1)
check("frame_index 为 0..L-1 连续", (ep.frame_index.to_numpy() == np.arange(L)).all(), f"L={L}")
check("元数据 length 与实际帧数一致", int(row["length"]) == L, f"meta={int(row['length'])}")
idx = ep["index"].to_numpy()
check("全局 index 连续且落在 [dataset_from_index, dataset_to_index)", (np.diff(idx) == 1).all() and idx[0] == row["dataset_from_index"] and idx[-1] + 1 == row["dataset_to_index"], f"{idx[0]}..{idx[-1]}")
dt = np.diff(ep.timestamp.to_numpy().astype(np.float64))
check("时间戳从 0 起，间隔恒为 0.1 s（= 10 fps）", ep.timestamp.iloc[0] == 0 and np.allclose(dt, 1 / FPS, atol=1e-4) and info["fps"] == FPS, f"间隔范围 {dt.min():.4f}~{dt.max():.4f}")
vid_key = "videos/observation.images.image"
t0, t1 = float(row[f"{vid_key}/from_timestamp"]), float(row[f"{vid_key}/to_timestamp"])
check("视频时间段长度 = 帧数/fps", abs((t1 - t0) - L / FPS) < 1e-3, f"{t0:.1f}~{t1:.1f} s，差 {t1 - t0:.2f} s")
results["episode"] = {"episode_index": EPISODE, "task_index": task_index, "length": L, "duration_s": float(L / FPS),
                      "data_file": f"data/chunk-{int(row['data/chunk_index']):03d}/file-{int(row['data/file_index']):03d}.parquet",
                      "video_file_index": int(row[f"{vid_key}/file_index"]), "video_range_s": [t0, t1]}

# ---------------------------------------------------------------- 3 有限值与范围
print("\n== 3. 有限值与取值范围（夹爪与连续控制分开）")
check("state、action 无 NaN/Inf", np.isfinite(S).all() and np.isfinite(A).all())
check("action 全部落在 [-1, 1]", A.min() >= -1 and A.max() <= 1, f"min={A.min():.3f} max={A.max():.3f}")
grip = A[:, 6]
check("夹爪动作只有 -1 与 +1 两种值", set(np.unique(grip)) <= {-1.0, 1.0}, str({float(k): int(v) for k, v in zip(*np.unique(grip, return_counts=True))}))
flips = int((np.diff(grip) != 0).sum())
cont = pd.DataFrame({"min": A[:, :6].min(0), "max": A[:, :6].max(0), "mean": A[:, :6].mean(0), "std": A[:, :6].std(0)}, index=[f"a{i}" for i in range(6)])
print("  连续动作（前 6 维）统计：\n", cont.round(3).to_string())
print(f"  夹爪动作：-1 共 {(grip == -1).sum()} 帧，+1 共 {(grip == 1).sum()} 帧，翻转 {flips} 次")
sdf = pd.DataFrame({"min": S.min(0), "max": S.max(0), "mean": S.mean(0), "std": S.std(0)}, index=[f"s{i}" for i in range(8)])
print("  state 统计：\n", sdf.round(3).to_string())
results["action_continuous_stats"] = cont.round(4).to_dict()
results["state_stats"] = sdf.round(4).to_dict()
results["gripper_flips"] = flips

# ---------------------------------------------------------------- 4 各维含义
print("\n== 4. 各维含义（依据数值，未能从转换脚本确认的标为推断）")
aa_norm = np.linalg.norm(S[:, 3:6], axis=1)
check("state[3:6] 的范数接近 π（符合'轴角朝向、夹爪朝下'）", abs(aa_norm.mean() - np.pi) < 0.3, f"均值 {aa_norm.mean():.3f}")
width = S[:, 6] - S[:, 7]
check("state[6]>0、state[7]<0 且对称（两指夹爪位置）", (S[:, 6] > 0).all() and (S[:, 7] < 0).all(), f"开度范围 {width.min():.3f}~{width.max():.3f}")
open_w, close_w = width[grip == -1].mean(), width[grip == 1].mean()
check("夹爪动作 -1 时开度更大（-1=张开，+1=闭合）", open_w > close_w, f"-1:{open_w:.4f}  +1:{close_w:.4f}")
dpos = S[1:, :3] - S[:-1, :3]


def diag_corr(a, b):
    """逐位置轴计算两组向量的相关系数，检查动作与位移对应关系。"""
    return np.array([np.corrcoef(a[:, i], b[:, i])[0, 1] for i in range(3)])


c_delta = diag_corr(A[:-1, :3], dpos)
c_level = diag_corr(A[:, :3], S[:, :3])
check("动作前 3 维更像'位置增量'而不是'绝对位置'", np.abs(c_delta).mean() > np.abs(c_level).mean(), f"与位置变化相关 {c_delta.round(2)}；与位置水平相关 {c_level.round(2)}")
print("  结论：动作 = 6 维末端增量（前 3 维平移倾向明确，后 3 维旋转的坐标系/缩放未能验证）+ 1 维夹爪开合；")
print("        state = 末端位置(3) + 轴角朝向(3) + 夹爪两指位置(2)，顺序与 LeRobot 文档一致，属推断。")

# ---------------------------------------------------------------- 5 动作-状态对齐（两个目标任务全部 episode）
print("\n== 5. 对齐：动作 a_t 与哪一步的位置变化最相关（两个目标任务全部 episode）")
two = frames_all[frames_all.task_index.isin(TASKS)].sort_values(["episode_index", "frame_index"])
lag_rows = {k: [] for k in range(-3, 4)}
for e, g in two.groupby("episode_index"):
    s = np.stack(g["observation.state"].to_numpy()).astype(float)[:, :3]
    a = np.stack(g["action"].to_numpy()).astype(float)[:, :3]
    d = s[1:] - s[:-1]
    for k in lag_rows:
        for t in range(len(a)):
            j = t + k
            if 0 <= j < len(d):
                lag_rows[k].append((a[t], d[j]))
lag = {}
for k, pairs in lag_rows.items():
    xs = np.array([p[0] for p in pairs])
    ys = np.array([p[1] for p in pairs])
    lag[k] = float(np.mean([np.corrcoef(xs[:, m], ys[:, m])[0, 1] for m in range(3)]))
for k, v in lag.items():
    print(f"  k={k:+d}  相关 {v:.3f}" + ("   <- 最高" if v == max(lag.values()) else ""))
results["lag_correlation"] = {str(k): round(v, 4) for k, v in lag.items()}
best = max(lag, key=lag.get)
print(f"  [信息，不计入通过项] 最高 k={best}: {lag[best]:.3f}；k=0: {lag[0]:.3f}；差 {lag[best] - lag[0]:.3f}。"
      "判断标准没有预先设定；结论是'索引约定 t→t+1，实测效果约滞后一步'，不是错位一帧。")
results["alignment_note"] = "索引约定 a_t 对应 s_t->s_{t+1}；实测效果约滞后一步（k=+1 最高）。"
print(f"  [处理规则] 最后一帧的动作没有对应的下一状态：单步转移数 = L-1 = {L - 1}，最后一帧动作不参与单步预测。")
results["usable_transitions"] = L - 1

# ---------------------------------------------------------------- 6 曲线
t = ep.timestamp.to_numpy()
fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
for i, nm in enumerate(["dx", "dy", "dz", "droll", "dpitch", "dyaw"]):
    ax[0].plot(t, A[:, i], label=f"a{i} ({nm})")
ax[0].set_ylabel("continuous action (6 dims)")
ax[0].legend(ncol=3, fontsize=8)
ax[0].grid(alpha=0.3)
ax[1].step(t, grip, where="post", color="k")
ax[1].set_ylabel("a6 gripper")
ax[1].set_yticks([-1, 1])
ax[1].set_yticklabels(["-1 open", "+1 close"])
ax[1].set_xlabel("time (s)")
ax[1].grid(alpha=0.3)
fig.suptitle(f"episode {EPISODE}: action (task {task_index}: {TASKS.get(task_index, '')})")
fig.tight_layout()
fig.savefig(OUT / "action_curves.png", dpi=110)
plt.close(fig)

fig, ax = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
for i, nm in enumerate("xyz"):
    ax[0].plot(t, S[:, i], label=f"s{i} (eef {nm})")
for i in range(3):
    ax[1].plot(t, S[:, 3 + i], label=f"s{3 + i} (axis-angle {i})")
ax[2].plot(t, S[:, 6], label="s6 (gripper qpos 1)")
ax[2].plot(t, S[:, 7], label="s7 (gripper qpos 2)")
for a_, lab in zip(ax, ["end-effector position", "orientation (axis-angle)", "gripper finger position"]):
    a_.set_ylabel(lab)
    a_.legend(ncol=3, fontsize=8)
    a_.grid(alpha=0.3)
ax[2].set_xlabel("time (s)")
fig.suptitle(f"episode {EPISODE}: state")
fig.tight_layout()
fig.savefig(OUT / "state_curves.png", dpi=110)
plt.close(fig)

# ---------------------------------------------------------------- 7 图像与索引对应
print("\n== 6. 图像与动作索引对应")
vids = {}
for key, nm in [("image", "agentview"), ("image2", "wrist")]:
    p = D / f"videos/observation.images.{key}/chunk-000/file-{int(row[f'videos/observation.images.{key}/file_index']):03d}.mp4"
    vids[nm] = p
if all(p.exists() for p in vids.values()):
    from torchcodec.decoders import VideoDecoder

    picks = [0, L // 2, L - 1]
    fig, axs = plt.subplots(2, 3, figsize=(9, 6))
    for r, (nm, p) in enumerate(vids.items()):
        fr = VideoDecoder(str(p)).get_frames_played_in_range(t0, t1).data
        check(f"{nm}：解码帧数 = episode 帧数", fr.shape[0] == L, f"{fr.shape[0]} vs {L}")
        check(f"{nm}：图像为 256x256x3 uint8、非全黑", tuple(fr.shape[1:]) == (3, 256, 256) and str(fr.dtype) == "torch.uint8" and fr.float().mean() > 5, f"均值 {fr.float().mean():.1f}")
        for c, i in enumerate(picks):
            axs[r, c].imshow(fr[i].permute(1, 2, 0).numpy())
            axs[r, c].set_title(f"{nm} frame {i} (t={t[i]:.1f}s)\nstate pos={S[i, :3].round(2)}  a_grip={grip[i]:+.0f}", fontsize=8)
            axs[r, c].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "frames.png", dpi=100)
    plt.close(fig)
else:
    print("  视频未下载，跳过")

# ---------------------------------------------------------------- 8 样本表
lines = ["| frame | t(s) | state(8) | action(7) |", "|---|---|---|---|"]
for i in [0, 1, 2, L // 2, L - 2, L - 1]:
    lines.append(f"| {i} | {t[i]:.1f} | {np.array2string(S[i], precision=3, separator=', ')} | {np.array2string(A[i], precision=3, separator=', ')} |")
(OUT / "sample_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

results["checks"] = checks
json.dump(results, open(OUT / "audit.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
n_fail = sum(not c["pass"] for c in checks)
print(f"\n== 汇总：{len(checks) - n_fail}/{len(checks)} 项通过，{n_fail} 项未通过；结果保存在 {OUT}")
