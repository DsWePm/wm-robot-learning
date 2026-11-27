"""复现历史路线 A 的三种抓取策略输入对照；它不是当前联合生成策略。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ../learning/scripts/run_grasp_policy_pilot.py --smoke
    bash scripts/run.sh python ../learning/scripts/run_grasp_policy_pilot.py"""
import argparse
import csv
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from collect_branches import OBJ_KEYS
import closed_loop as cl
import encode_features as ef
from collect_branches import step as sim_step
from eval_wm import H, K, ROOT, load, probe_z, wd
from eval_grasp_keypoints import OUT, REPORT, clustered_difference
from run_monitor import RunLogger

N, STEPS = 8, 48
MODES = ("none", "dense", "key")
MANIFEST = ROOT / "learning/reports/d4-branches/manifest.csv"
D4 = ROOT / "wm-robot-lab/outputs/d4-branches"


@torch.inference_mode()
def forecast(model, f, state, actions, task, probe):
    """用历史 WM 预测未来视觉和状态，并汇总高度变化等策略输入。"""
    pred_f, pred_s, _ = model.rollout(f, state, actions, task, K)
    dz = (probe_z(probe, pred_f) - probe_z(probe, f[:, -1, None])) / 3.0
    relative_state = pred_s - state[:, -1, None]
    peak, peak_t = dz.max(1)
    last = relative_state[:, -1]
    fingers = relative_state[..., 6] - relative_state[..., 7]
    key = torch.stack((dz[:, 3], dz[:, 7], dz[:, 15], peak, dz[:, -4:].mean(1),
                       peak_t / (K - 1), (peak >= 1).float(), fingers.min(1).values,
                       last[:, 2], relative_state[torch.arange(len(peak), device=peak.device), peak_t, 2]), dim=1)
    return pred_f.half(), relative_state, dz, key


def current_input(f, st, actions, task):
    """从当前空间网格、机器人状态、上一步动作和任务编号构建策略条件。"""
    previous = actions[:, -1] if actions.shape[1] else st.new_zeros((len(st), 7))
    props = torch.cat((st[:, -1], previous, F.one_hot(task, 2)), dim=1)
    return f[:, -1].half(), props


def normalized_inputs(norm, store, rows, dev):
    """按缓存行号提取并标准化真实视觉、状态与动作历史。"""
    f = torch.as_tensor(store["feats"][rows], device=dev).float() / norm.img_scale
    s = torch.as_tensor((store["states"][rows] - norm.s_mean) / norm.s_std, device=dev)
    a = torch.as_tensor((store["actions"][rows[:, :-1]] - norm.a_mean) / norm.a_std, device=dev)
    return f, s, a


def prepare(model, norm, probe, store, index, dev, smoke, group):
    """按真实观测前缀构造历史策略样本，监督标签来自原始示教动作。"""
    sets = {}
    seqs = wd.build_sequences(index, {"train", "val"}, {"replay"})
    chunks = {split: [] for split in ("train", "val")}
    for seq in seqs:
        rows = seq["rows"]
        for t in range(0, len(rows) - N, 2):
            chunks[seq["meta"]["split"]].append((rows[max(0, t + 1 - H):t + 1], rows[t:t + N], seq["task"]))
    if smoke:
        chunks = {split: records[:80] for split, records in chunks.items()}
    log = RunLogger(f"{group}/policy-inputs", sum(map(len, chunks.values())), unit="观测", group=group)
    count = 0
    for split, records in chunks.items():
        fields = []
        for span in range(1, H + 1):
            rows = [example for example in records if len(example[0]) == span]
            for start in range(0, len(rows), 64):
                history, targets, tasks = zip(*rows[start:start + 64])
                labels = (store["actions"][np.stack(targets)] - norm.a_mean) / norm.a_std
                assert np.isfinite(labels).all()
                task = torch.tensor(tasks, device=dev)
                f, s, a = normalized_inputs(norm, store, np.stack(history), dev)
                inputs = (*current_input(f, s, a, task), *forecast(model, f, s, a, task, probe))
                fields.append((*[x.cpu() for x in inputs], torch.as_tensor(labels)))
                count += len(task)
                log.progress(count)
        sets[split] = tuple(torch.cat(parts).to(dev) for parts in zip(*fields))
        print(f"{split}: {len(sets[split][0])} observations and honest Route A forecasts", flush=True)
    log.finish("done")
    return sets


class ChunkPolicy(nn.Module):
    def __init__(self, mode):
        """按当前观测、完整前瞻或关键摘要模式建立历史动作块策略。"""
        super().__init__()
        self.mode = mode
        self.spatial = nn.Linear(128, 8)
        self.now = nn.Sequential(nn.Linear(128 + 17, 128), nn.LayerNorm(128), nn.GELU())
        self.forecast_width = K * (128 + 8 + 1)
        self.future = nn.Sequential(nn.Linear(self.forecast_width, 64), nn.LayerNorm(64), nn.GELU())
        self.actions = nn.Sequential(nn.Linear(192, 128), nn.GELU(), nn.Dropout(0.05), nn.Linear(128, N * 7))

    def forward(self, image, props, pf=None, ds=None, dz=None, key=None):
        """融合当前观测与所选前瞻表示，输出固定长度动作块。"""
        current = self.now(torch.cat((self.spatial(image.float()).flatten(1), props), dim=1))
        if self.mode == "dense":
            visual = self.spatial(pf.float()).flatten(2)
            extra = torch.cat((visual, ds, dz[..., None]), dim=-1).flatten(1)
        elif self.mode == "key":
            extra = F.pad(key, (0, self.forecast_width - key.shape[1]))
        else:
            extra = image.new_zeros((len(image), self.forecast_width), dtype=torch.float32)
        return self.actions(torch.cat((current, self.future(extra)), dim=1)).reshape(-1, N, 7)


def action_loss(pred, goal):
    """计算六维连续动作 MSE 与夹爪二分类损失的既有加权和。"""
    return F.mse_loss(pred[..., :6], goal[..., :6]) + 0.4 * F.binary_cross_entropy_with_logits(
        pred[..., 6], (goal[..., 6] > 0).float())


def fit_policies(data, seeds, dev, directory, smoke, group, fit_modes):
    """训练各历史输入对照，使用共同划分及验证规则保存权重。"""
    train, val = data["train"], data["val"]
    epochs = 3 if smoke else 36
    settings = {}
    for seed in seeds:
        for mode in fit_modes:
            torch.manual_seed(seed)
            order = torch.Generator().manual_seed(seed)
            policy = ChunkPolicy(mode).to(dev)
            opt = torch.optim.AdamW(policy.parameters(), lr=0.001, weight_decay=0.01)
            best = float("inf")
            log = RunLogger(f"{group}/policy-{mode}-{seed}", epochs, unit="轮", group=group)
            for epoch in range(1, epochs + 1):
                policy.train()
                tr_loss = 0.0
                for batch in torch.randperm(len(train[0]), generator=order).split(96):
                    records = [x[batch] for x in train]
                    loss = action_loss(policy(*records[:-1]), records[-1])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
                    opt.step()
                    tr_loss += float(loss.detach()) * len(batch)
                policy.eval()
                with torch.no_grad():
                    errors = [float(action_loss(policy(*(x[i:i + 96] for x in val[:-1])), val[-1][i:i + 96]))
                              for i in range(0, len(val[0]), 96)]
                vl = float(np.average(errors, weights=[min(96, len(val[0]) - i) for i in range(0, len(val[0]), 96)]))
                log.log(epoch, {"train/action": tr_loss / len(train[0]), "val/action": vl})
                if vl < best:
                    best, best_epoch = vl, epoch
                    torch.save(policy.state_dict(), directory / f"{mode}-{seed}.pt")
                if epoch - best_epoch >= 7:
                    break
            settings[f"{mode}-{seed}"] = {"val_loss": best, "epoch": best_epoch}
            log.finish("early_stopped" if epoch < epochs else "done", summary=settings[f"{mode}-{seed}"])
            print(f"policy {mode} seed {seed}: val {best:.4f} at epoch {best_epoch}", flush=True)
    return settings


class Observer:
    def __init__(self, norm, dev):
        """加载冻结视觉编码器、PCA 与训练标准化参数。"""
        self.dev, self.norm = dev, norm
        self.encoder = ef.build_visual_encoder().to(dev).eval()
        self.encoder.avgpool = nn.Identity()
        with np.load(wd.STORE / "pca.npz") as pca:
            self.mean = torch.as_tensor(pca["mean"], dtype=torch.float32, device=dev)
            self.components = torch.as_tensor(pca["components"].T.copy(), dtype=torch.float32, device=dev)
        assert self.components.shape == (512, 128)
        self.nt = norm.to_torch(dev)

    @torch.inference_mode()
    def features(self, images, states):
        """将真实画面编码为逐格子 PCA 特征，供历史策略和 WM 共用。"""
        x = torch.as_tensor(np.stack(images)).permute(0, 3, 1, 2)
        raw = self.encoder(ef.preprocess(x, ef.DEFAULT_SIZE).to(self.dev)).reshape(len(images), 512, 16)
        cells = raw.transpose(1, 2).half().float()
        f = ((cells - self.mean) @ self.components).half().float() / self.norm.img_scale
        st = torch.as_tensor(np.stack(states), dtype=torch.float32, device=self.dev)
        return f[None], ((st - self.nt["s_mean"]) / self.nt["s_std"])[None]


def evaluation_points():
    """读取配对抓取起点清单，并去除重复的任务、回合和时刻。"""
    with MANIFEST.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    points = []
    for r in rows:
        if r["split"] != "test" or r["point_kind"] != "grasp" or r["kind"] != "control" or r["prefix_bitexact"] != "1":
            continue
        key = (int(r["task"]), int(r["episode"]), int(r["t"]))
        if key not in seen:
            points.append(r)
            seen.add(key)
    overlap = {(int(r["task"]), int(r["init"])) for r in rows if r["split"] == "train"}
    return sorted(points, key=lambda r: (int(r["task"]), int(r["episode"]), int(r["t"]))), overlap


@torch.inference_mode()
def run_point(env, init, r, prefix, reference, policy, model, encoder, probe):
    """从指定真实回放前缀开始，执行某一种历史策略并记录抓取结果。"""
    t, task_id = int(r["t"]), int(r["task"])
    env_obs = cl.reset_to(env, init, int(r["layout_seed"]))
    images, states, acts = deque(maxlen=H), deque(maxlen=H), deque(maxlen=H - 1)

    def remember(obs):
        """收集复原前缀中的实际图像和机械臂状态，保持历史对齐。"""
        images.append(cl.obs_image(obs))
        states.append(cl.state_from_obs(obs))

    if t < H:
        remember(env_obs)
    for i, a in enumerate(prefix):
        env_obs = sim_step(env, a)
        if i + 1 >= max(0, t - H + 1):
            acts.append(a)
            remember(env_obs)
    assert len(images) == len(acts) + 1 and np.array_equal(cl.state_from_obs(env_obs), reference), (
        "D4 start could not be reproduced", task_id, int(r["episode"]), t)
    z0 = float(env_obs[OBJ_KEYS[0]][2])
    rise = []
    task = torch.tensor([wd.TASK_INDEX[task_id]], device=encoder.dev)
    for _ in range(STEPS // N):
        if policy.mode == "none":
            img, st = encoder.features([images[-1]], [states[-1]])
        else:
            img, st = encoder.features(images, states)
        oa = torch.as_tensor(np.asarray(acts).reshape(1, -1, 7), dtype=torch.float32, device=encoder.dev)
        old_actions = (oa - encoder.nt["a_mean"]) / encoder.nt["a_std"]
        curr = current_input(img, st, old_actions, task)
        fut = forecast(model, img, st, old_actions, task, probe) if policy.mode != "none" else ()
        raw = policy(*curr, *fut)[0].cpu().numpy()
        action = np.clip(raw * encoder.norm.a_std + encoder.norm.a_mean, -1, 1).astype(np.float64)
        action[:, 6] = np.where(raw[:, 6] > 0, 1.0, -1.0)
        assert np.isfinite(action).all()
        for a in action:
            env_obs = sim_step(env, a)
            acts.append(a)
            remember(env_obs)
            rise.append((float(env_obs[OBJ_KEYS[0]][2]) - z0) * 100)
    lifted = np.asarray(rise) >= 3
    return {"max_lift_cm": float(max(rise)), "lift16": int(lifted[:16].any()), "lift48": int(lifted.any()),
            "held_three_steps": int((np.convolve(lifted.astype(int), np.ones(3, int), mode="valid") == 3).any())}


def read_control_trials(path):
    """只复用输入条件未受关键摘要读出改动影响的既有对照结果。"""
    with path.open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    reused = {}
    for r in rows:
        if r["mode"] not in ("none", "dense"):
            continue
        row = dict(r)
        for key in ("task", "episode", "t", "seed", "init", "init_seen_in_train", "lift16", "lift48", "held_three_steps"):
            row[key] = int(row[key])
        row["max_lift_cm"] = float(row["max_lift_cm"])
        key = tuple(row[k] for k in ("task", "episode", "t", "seed", "mode"))
        if key in reused or not np.isfinite(row["max_lift_cm"]):
            raise ValueError(f"Invalid previously recorded control trial: {key}")
        reused[key] = row
    return reused


def evaluate(points, overlap, seeds, dev, model, norm, probe, directory, report, group, reused):
    """加载历史各策略，在同一批抓取起点执行并保存配对轨迹。"""
    encoder = Observer(norm, dev)
    models = {}
    for seed in seeds:
        for mode in MODES:
            policy = ChunkPolicy(mode).to(dev).eval()
            policy.load_state_dict(torch.load(directory / f"{mode}-{seed}.pt", weights_only=True, map_location=dev))
            models[seed, mode] = policy
    log = RunLogger(f"{group}/closed-loop", len(points) * len(models), unit="回合", group=group)
    rows = []
    env_task, env = None, None
    with (report / "closed_loop.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, ("task", "episode", "t", "init", "init_seen_in_train", "seed", "mode",
                                         "max_lift_cm", "lift16", "lift48", "held_three_steps"))
        writer.writeheader()
        try:
            for r in points:
                task, episode, t, init = (int(r[k]) for k in ("task", "episode", "t", "init"))
                if task != env_task:
                    if env is not None:
                        env.close()
                    env, inits = cl.make_env(task, 256)
                    env_task = task
                with np.load(D4 / str(task) / f"ep{episode:04d}" / "replay.npz") as data:
                    prefix, reference = data["actions"][:t], data["states"][t]
                for (seed, mode), policy in models.items():
                    meta = {"task": task, "episode": episode, "t": t, "init": init,
                            "init_seen_in_train": int((task, init) in overlap), "seed": seed, "mode": mode}
                    key = (task, episode, t, seed, mode)
                    if key in reused:
                        row = reused[key]
                        if any(row[name] != value for name, value in meta.items()):
                            raise ValueError(f"Previous trial metadata differs: {key}")
                    else:
                        metrics = run_point(env, inits[init], r, prefix, reference, policy, model, encoder, probe)
                        row = {**meta, **metrics}
                    rows.append(row)
                    writer.writerow(row)
                    stream.flush()
                    log.progress(len(rows))
                running = {mode: sum(row["lift48"] for row in rows if row["mode"] == mode) /
                           sum(row["mode"] == mode for row in rows) for mode in MODES}
                log.log(len(rows), {f"{mode}/lift_rate": rate for mode, rate in running.items()})
                print(f"{len(rows)}/{log.meta['total']} trials; task {task}, episode {episode}, t={t}; lift rates {running}",
                      flush=True)
        finally:
            if env is not None:
                env.close()
    log.finish("done")
    return rows


def summarize(rows, settings, seeds):
    """按策略输入模式汇总抬起结果、步数与配对差异。"""
    rates = {}
    for name in MODES:
        part = [r for r in rows if r["mode"] == name]
        rates[name] = {"n": len(part), "lift16": sum(r["lift16"] for r in part),
                       "lift48": sum(r["lift48"] for r in part), "held_three_steps": sum(r["held_three_steps"] for r in part),
                       "mean_max_lift_cm": float(np.mean([r["max_lift_cm"] for r in part])),
                       "lift48_by_task": {str(task): [sum(r["lift48"] for r in part if r["task"] == task),
                                                     sum(r["task"] == task for r in part)] for task in sorted({r["task"] for r in part})},
                       "lift48_by_seed": {str(seed): [sum(r["lift48"] for r in part if r["seed"] == seed),
                                                     sum(r["seed"] == seed for r in part)] for seed in seeds}}
    paired = {mode: {(r["task"], r["episode"], r["t"], r["seed"]): r["lift48"] for r in rows if r["mode"] == mode}
              for mode in MODES}
    return {
        "checkpoint": "mse_seed0", "foresight_steps": K, "chunk_steps": N, "simulation_steps": STEPS, "seeds": seeds,
        "paired_starts": len({(r["task"], r["episode"], r["t"]) for r in rows}),
        "episodes": len({(r["task"], r["episode"]) for r in rows}),
        "starts_with_init_seen_in_train": len({(r["task"], r["episode"], r["t"]) for r in rows if r["init_seen_in_train"]}),
        "train_val": settings, "modes": rates,
        "paired_lift48_cluster_bootstrap_95": {f"{a}_minus_{b}": clustered_difference(paired[a], paired[b])
                                               for a, b in (("key", "dense"), ("key", "none"), ("dense", "none"))},
    }


def main():
    """组织本文件执行流程：复现历史路线 A 的三种抓取策略输入对照；它不是当前联合生成策略。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    reuse = parser.add_mutually_exclusive_group()
    reuse.add_argument("--eval-only", action="store_true", help="Reuse saved action heads.")
    reuse.add_argument("--reuse-controls-from", type=Path,
                       help="Reuse saved no-foresight and dense fits and their completed trials, and fit all key heads.")
    args = parser.parse_args()
    dev = "cuda"
    group = "grasp-keypoints-smoke" if args.smoke else "grasp-keypoints"
    directory = OUT / ("pilot-smoke" if args.smoke else "pilot")
    report = directory if args.smoke else REPORT
    directory.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    seeds = [7] if args.smoke else [7, 8, 9]
    model, norm, _ = load("mse_seed0", dev)
    with np.load(OUT / "bowl_probe.npz") as p:
        probe = {key: torch.as_tensor(p[key], dtype=torch.float32, device=dev) for key in p.files}
    fits_file = directory / "fits.json"
    prior = read_control_trials(args.reuse_controls_from) if args.reuse_controls_from else {}
    existing_fits = json.loads(fits_file.read_text(encoding="utf-8")) if args.eval_only or args.reuse_controls_from else {}
    settings = dict(existing_fits)
    if args.reuse_controls_from:
        print(f"Keeping {len(prior)} completed no-foresight and dense trials.", flush=True)
    if not args.eval_only:
        store, index = wd.load_store()
        data = prepare(model, norm, probe, store, index, dev, args.smoke, group)
        del store
        fit_modes = ("key",) if args.reuse_controls_from else MODES
        settings.update(fit_policies(data, seeds, dev, directory, args.smoke, group, fit_modes))
        del data
        fits_file.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        torch.cuda.empty_cache()
    points, overlap = evaluation_points()
    results = evaluate(points[:2] if args.smoke else points, overlap, seeds, dev, model, norm, probe, directory, report, group, prior)
    summary = summarize(results, settings, seeds)
    summary["reused_unchanged_control_trials"] = len(prior)
    (report / "closed_loop.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Report: {report / 'closed_loop.json'}", flush=True)


if __name__ == "__main__":
    main()
