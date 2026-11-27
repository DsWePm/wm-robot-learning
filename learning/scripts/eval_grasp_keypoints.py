"""评估历史 WM 在抓取关键时刻的视觉预测与后果读出，检查关键摘要是否有预测价值。

cd ~/Job/wm-robot-lab
    bash scripts/run.sh python ../learning/scripts/eval_grasp_keypoints.py
    bash scripts/run.sh python ../learning/scripts/eval_grasp_keypoints.py --reuse-curves --compare-horizons"""
import argparse
import csv
import json
from collections import defaultdict

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

from eval_wm import H, K, ROOT, bowl_probe, load, probe_z, wd
from run_monitor import RunLogger

OUT = ROOT / "wm-robot-lab/outputs/grasp-keypoints"
REPORT = ROOT / "learning/reports/grasp-keypoints"
MODELS = tuple(f"{kind}_seed{seed}" for kind in ("mse", "diffusion") for seed in range(3))


def grasp_candidates(index):
    """选择训练、验证和测试分区中满足既有抓取条件的分支。"""
    sequences = wd.build_sequences(index, {"train", "val", "test"}, {"branch"})
    return [seq for seq in sequences
            if seq["meta"]["point_kind"] == "grasp" and seq["meta"]["point_src"] == "replay"
            and seq["meta"]["branch_kind"] != "bc" and seq["meta"]["t"] >= H - 1]


def group_points(meta, subset):
    """按任务、示教和分支时刻分组，保持同起点对照对应。"""
    points = defaultdict(list)
    for i in subset:
        m = meta[i]
        points[m["task"], m["episode"], m["point"]].append(i)
    return {key: np.asarray(indices) for key, indices in points.items() if len(indices) > 1}


def describe_curve(curve):
    """把高度曲线概括为末值、峰值、峰值时刻和末段平均高度。"""
    return np.stack((curve[:, -1], curve.max(1), curve.argmax(1) / (curve.shape[1] - 1),
                     curve[:, -4:].mean(1)), axis=1)


def fit_event(x, y, train):
    """只用训练样本拟合标准化线性事件读出，再返回各分区得分。"""
    avg = x[train].mean(0)
    scale = np.maximum(x[train].std(0), 1e-5)
    design = np.column_stack(((x - avg) / scale, np.ones(len(x))))
    xt, yt = design[train], y[train]

    def objective(weights):
        """计算事件读出的逻辑回归目标与正则梯度。"""
        logits = xt @ weights
        penalty = 0.05 * weights[:-1]
        value = (np.logaddexp(0, logits) - yt * logits).mean()
        gradient = xt.T @ (expit(logits) - yt) / len(yt)
        gradient[:-1] += penalty
        return value + 0.5 * (weights[:-1] @ penalty), gradient

    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
    if not fit.success:
        raise RuntimeError(f"Event readout fit failed: {fit.message}")
    return expit(design @ fit.x)


def balanced_acc(pred, y):
    """分别计算正负样本命中率，再取均值。"""
    return float((pred[y].mean() + (~pred[~y]).mean()) / 2)


def score_metrics(score, y, points, val, test, meta):
    """仅用验证分区选择事件阈值，再统计规定分区的识别指标。"""
    thresholds = np.r_[np.unique(score[val]), np.nextafter(score[val].max(), np.inf)]
    threshold = max(thresholds, key=lambda q: balanced_acc(score[val] >= q, y[val]))
    positives = int(y[test].sum())
    n = len(test)
    ranks = rankdata(score[test])
    auc = (ranks[y[test]].sum() - positives * (positives + 1) / 2) / (positives * (n - positives))
    pairs, flip, picked = [], [], {}
    for key, inds in points.items():
        labels = y[inds]
        comparison = score[inds[labels], None] - score[inds[~labels]][None]
        pairs.extend((np.sign(comparison).ravel() + 1) / 2)
        picked[key] = float(labels[score[inds] == score[inds].max()].mean())
        control = [i for i in inds if meta[i]["branch_kind"] == "control"]
        gripper = [i for i in inds if meta[i]["branch_kind"] == "gripper"]
        if control and gripper and y[control[0]] != y[gripper[0]]:
            a, b = control[0], gripper[0]
            flip.append(float((1 + np.sign(score[a] - score[b]) * (1 if y[a] else -1)) / 2))
    return {
        "auc": float(auc), "balanced_accuracy_validation_threshold": balanced_acc(score[test] >= threshold, y[test]),
        "accuracy_validation_threshold": float(np.mean((score[test] >= threshold) == y[test])),
        "threshold": float(threshold), "mixed_pairs": len(pairs), "pair_win_rate": float(np.mean(pairs)) if pairs else None,
        "control_vs_flip_mixed": len(flip), "control_vs_flip_win_rate": float(np.mean(flip)) if flip else None,
        "choice_lift_rate": float(np.mean(list(picked.values()))),
    }, picked


def clustered_difference(first, second):
    """按示教回合聚合配对差异，避免将同一回合的相关样本当作独立证据。"""
    episodes = defaultdict(list)
    for key in first:
        episodes[key[:2]].append(first[key] - second[key])
    sums = np.asarray([(np.sum(values), len(values)) for values in episodes.values()])
    rng = np.random.default_rng(20261123)
    sampled = sums[rng.integers(len(sums), size=(4000, len(sums)))].sum(1)
    return [float(x) for x in np.quantile(sampled[:, 0] / sampled[:, 1], [0.025, 0.975])]


@torch.inference_mode()
def forecast_curve(model, probe, features, states, acts, task, baseline, samples):
    """用冻结世界模型生成未来特征，再读取对应的碗高度曲线。"""
    curves = []
    gen = torch.Generator(device=features.device).manual_seed(20261123)
    for start in range(0, len(task), 32):
        section = slice(start, start + 32)
        draws = []
        for _ in range(samples):
            f, _, _ = model.rollout(features[section], states[section], acts[section, :H - 1],
                                    task[section], K, future_actions=acts[section, H - 1:],
                                    diff_steps=10, gen=gen)
            draws.append(probe_z(probe, f))
        curves.append((torch.stack(draws).mean(0) - baseline[section, None]).cpu().numpy())
    return np.concatenate(curves)


@torch.inference_mode()
def longer_peak_scores(model, probe, f, states, actions, recorded, task, baseline):
    """从同一预测块继续使用意图动作或真实记录动作，比较后续峰值证据。"""
    scores = []
    for start in range(0, len(task), 32):
        ids = slice(start, start + 32)
        current_f, current_s, current_task = f[ids], states[ids], task[ids]
        prefix = actions[ids, :H - 1]
        block = actions[ids, H - 1:]
        first_f, first_s, first_a = model.rollout(current_f, current_s, prefix, current_task, K, future_actions=block)
        ctx = (torch.cat((current_f, first_f), 1), torch.cat((current_s, first_s), 1),
               torch.cat((prefix, first_a), 1), current_task)
        imagined = model.rollout(*ctx, 32)[0]
        oracle = model.rollout(*ctx, 32, future_actions=recorded[ids, K:])[0]
        first_z = probe_z(probe, first_f)
        imagine_z = torch.cat((first_z, probe_z(probe, imagined)), 1)
        oracle_z = torch.cat((first_z, probe_z(probe, oracle)), 1)
        peak = torch.stack((imagine_z[:, :32].max(1).values, imagine_z.max(1).values,
                            oracle_z.max(1).values), 1)
        scores.append((peak - baseline[ids, None]).cpu().numpy())
    return np.concatenate(scores)


def main():
    """组织本文件执行流程：评估历史 WM 在抓取关键时刻的视觉预测与后果读出，检查关键摘要是否有预测价值。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--reuse-curves", action="store_true")
    parser.add_argument("--compare-horizons", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    logger = RunLogger("grasp-keypoints/forecast", len(args.models), unit="模型", group="grasp-keypoints")
    dev = "cuda"
    store, index = wd.load_store()
    candidates = grasp_candidates(index)
    meta = [seq["meta"] for seq in candidates]
    context_and_action = np.stack([s["rows"][s["meta"]["t"] - H + 1:s["meta"]["t"] + K] for s in candidates])
    future = np.stack([s["rows"][s["meta"]["t"] + 1:s["meta"]["t"] + 49] for s in candidates])
    task = torch.tensor([s["task"] for s in candidates], device=dev)
    splits = {name: np.asarray([i for i, m in enumerate(meta) if m["split"] == name])
              for name in ("train", "val", "test")}
    train, val, test = (splits[k] for k in ("train", "val", "test"))
    extended, evaluation_ids = [], np.r_[val, test]
    points = group_points(meta, test)
    for indices in points.values():
        histories = context_and_action[indices, :H]
        assert np.all(histories[:, :-1] == histories[0, :-1])
        assert np.all(store["states"][histories[:, -1]] == store["states"][histories[0, -1]])

    rises = (store["objects"][future, 0, 2] - store["objects"][context_and_action[:, H - 1], 0, 2, None]) * 100
    action = store["actions"][context_and_action[:, H - 1:]]
    assert np.isfinite(action).all()
    closed = action[..., 6] > 0
    was_closed = store["actions"][context_and_action[:, H - 2], 6] > 0
    onsets = closed & ~np.column_stack((was_closed, closed[:, :-1]))
    close_step = np.where(onsets.any(1), onsets.argmax(1), -1)
    after_close = np.full(len(meta), np.nan)
    for i in np.flatnonzero(close_step >= 0):
        k = close_step[i]
        origin = rises[i, k - 1] if k > 0 else 0
        after_close[i] = rises[i, k:k + K].max() - origin
    curves, image_baseline, norm = {}, None, None
    if args.reuse_curves:
        keys = ("split", "task", "episode", "point", "t", "branch_kind")
        with (REPORT / "forecast_candidates.csv").open(encoding="utf-8") as stream:
            previous = [tuple(row[k] for k in keys) for row in csv.DictReader(stream)]
        if previous != [tuple(str(row[k]) for k in keys) for row in meta]:
            raise ValueError("Cached predictions do not match the current candidate order.")
        with np.load(OUT / "height_curves.npz") as data:
            curves = {name: data[name] for name in ("true_image_probe16", *args.models)}
        if any(x.shape != (len(meta), K) or not np.isfinite(x).all() for x in curves.values()):
            raise ValueError("Invalid cached prediction curves.")
    for i, name in enumerate(args.models, 1):
        model, model_norm, _ = load(name, dev)
        if norm is None:
            norm = model_norm
            probe = bowl_probe(store, index, norm)
            image = torch.as_tensor(store["feats"][context_and_action[:, :H]], device=dev).float() / norm.img_scale
            state = torch.as_tensor((store["states"][context_and_action[:, :H]] - norm.s_mean) / norm.s_std, device=dev)
            actu = torch.as_tensor((store["actions"][context_and_action] - norm.a_mean) / norm.a_std, device=dev)
            image_baseline = probe_z(probe, image[:, -1])
            target = torch.as_tensor(store["feats"][future[:, :K]], device=dev).float() / norm.img_scale
            curves["true_image_probe16"] = (probe_z(probe, target) - image_baseline[:, None]).cpu().numpy()
            del target
        assert model_norm.state_dict() == norm.state_dict()
        draws = 2 if model.img_head == "diffusion" else 1
        source = "cached" if args.reuse_curves else f"{draws} samples"
        print(f"{i}/{len(args.models)} {name}: {len(meta)} candidates, k={K}, {source}", flush=True)
        if not args.reuse_curves:
            curves[name] = forecast_curve(model, probe, image, state, actu, task, image_baseline, draws)
            np.savez_compressed(OUT / "height_curves.npz", **curves)
        if args.compare_horizons and name.startswith("mse_") and model.img_head == "mse":
            recorded_rows = np.column_stack((context_and_action[evaluation_ids, H - 1], future[evaluation_ids, :-1]))
            recorded = torch.as_tensor((store["actions"][recorded_rows] - norm.a_mean) / norm.a_std, device=dev)
            print(f"{name}: longer forecast without recorded continuation, then a diagnostic oracle", flush=True)
            extended.append(longer_peak_scores(model, probe, image[evaluation_ids], state[evaluation_ids],
                                                actu[evaluation_ids], recorded, task[evaluation_ids],
                                                image_baseline[evaluation_ids]))
        logger.progress(i)
        del model
    probe_params = {k: v.detach().cpu().numpy() for k, v in probe.items() if k in {"W", "xm", "ym"}}
    np.savez(OUT / "bowl_probe.npz", **probe_params)
    curves.update({name: np.mean([curve for run, curve in curves.items() if run.startswith(name + "_")], axis=0)
                   for name in ("mse", "diffusion") if any(run.startswith(name + "_") for run in curves)})
    result = {
        "checkpoints": args.models, "horizon": K, "lift_cm": 3.0,
        "excluded": "BC feedback candidates and starts with fewer than 8 observed frames",
        "n_by_split": {split: len(inds) for split, inds in splits.items()},
        "n_test_points": len(points), "n_test_episodes": len({p[:2] for p in points}),
        "true_frame_probe_rmse_xyz_cm": probe["rmse_cm_test_xyz"], "outcomes": {},
    }
    by_horizon_scores = {}
    result["observed_lift_by_step_test"] = {
        str(h): int((rises[test, :h].max(1) >= 3).sum()) for h in (8, 16, 24, 32, 40, 48)
    }
    reaches = rises[test] >= 3
    first_steps = reaches[reaches.any(1)].argmax(1) + 1
    eligible = test[close_step[test] >= 0]
    result["timing_test"] = {
        "lift_step_quartiles": np.quantile(first_steps, [0, 0.25, 0.5, 0.75, 1]).tolist() if len(first_steps) else [],
        "close_in_first_16": len(eligible),
        "lift_by_16_from_original_start_on_same_candidates": int((rises[eligible, :K].max(1) >= 3).sum()),
        "lift_by_16_from_first_close_on_same_candidates": int((after_close[eligible] >= 3).sum()),
        "lift_by_48_from_original_start_on_same_candidates": int((rises[eligible].max(1) >= 3).sum()),
    }
    for horizon in (16, 48):
        y = rises[:, :horizon].max(1) >= 3
        counts = {name: int(y[inds].sum()) for name, inds in splits.items()}
        if not (y[test].any() and (~y[test]).any() and y[val].any() and (~y[val]).any()):
            result["outcomes"][str(horizon)] = {
                "lift_counts_by_split": counts, "models": {},
                "reason": "No positive or no negative examples in the validation or held-out test split.",
            }
            continue
        scores = {name + "_peak": curve.max(1) for name, curve in curves.items()}
        if horizon == 48 and extended:
            extra_names = ("mse_intent_after16_k32_peak", "mse_intent_after16_k48_peak",
                           "mse_recorded_continuation_k48_peak")
            for name, values in zip(extra_names, np.mean(extended, axis=0).T):
                scores[name] = np.full(len(meta), np.nan)
                scores[name][evaluation_ids] = values
        scores["control"] = np.asarray([m["branch_kind"] == "control" for m in meta], dtype=float)
        scores["action_only"] = fit_event(action.reshape(len(action), -1), y, train)
        for name in ("mse", "diffusion"):
            if name in curves:
                scores[f"{name}_timeline_readout"] = fit_event(curves[name], y, train)
                scores[f"{name}_key_readout"] = fit_event(describe_curve(curves[name]), y, train)
        values, choices = {}, {}
        for name, score in scores.items():
            values[name], choices[name] = score_metrics(score, y, points, val, test, meta)
        random = {key: float(y[inds].mean()) for key, inds in points.items()}
        oracle = float(np.mean([y[inds].any() for inds in points.values()]))
        gaps = {}
        for comparison in (("mse_key_readout", "mse_timeline_readout"), ("mse_peak", "random"),
                           ("mse_key_readout", "action_only")):
            first, second = comparison
            if first in choices and (second in choices or second == "random"):
                gaps[f"{first}_minus_{second}"] = clustered_difference(choices[first], choices.get(second, random))
        result["outcomes"][str(horizon)] = {
            "lift_counts_by_split": counts,
            "random_choice_rate": float(np.mean(list(random.values()))), "oracle_choice_rate": oracle,
            "models": values, "choice_diff_cluster_bootstrap_95": gaps,
        }
        by_horizon_scores[horizon] = scores
    with (REPORT / "forecast_candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["split", "task", "episode", "point", "t", "branch_kind"]
        writer = csv.DictWriter(stream, [*fields, "lift16_cm", "lift48_cm", "first_close_control_index",
                                       "lift_next_16_after_first_close_cm", *(f"{name}_{k}" for k, scores in by_horizon_scores.items() for name in scores)])
        writer.writeheader()
        for i, m in enumerate(meta):
            row = {f: m[f] for f in fields}
            row.update(lift16_cm=float(rises[i, :16].max()), lift48_cm=float(rises[i].max()))
            if close_step[i] >= 0:
                row.update(first_close_control_index=int(close_step[i]), lift_next_16_after_first_close_cm=float(after_close[i]))
            row.update({f"{name}_{k}": float(score[i]) for k, scores in by_horizon_scores.items()
                        for name, score in scores.items() if np.isfinite(score[i])})
            writer.writerow(row)
    (REPORT / "forecast.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    logger.finish("done", summary={"test_candidates": len(test), "test_points": len(points)})
    print(f"Report: {REPORT / 'forecast.json'}", flush=True)


if __name__ == "__main__":
    main()
