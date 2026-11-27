"""离线统计持物判断误差、拒判覆盖和分数校准；示例门槛不写入运行控制器。"""

import numpy as np
import torch
from torch.nn import functional as F


@torch.inference_mode()
def predict_logits(model, dataset, batch_size=64):
    """按时间顺序评估全部观测；只返回当前持物logit，不生成或执行动作。"""
    model.eval()
    values = []
    for start in range(0, len(dataset.labels), batch_size):
        indices = np.arange(start, min(start + batch_size, len(dataset.labels)))
        values.append(model(dataset.observation(indices)).cpu())
    return torch.cat(values).numpy()


def equal_episode_bce(logits, dataset):
    """先在各示教明确标签上平均BCE，再等权平均示教，灰区不参与损失。"""
    losses = []
    for indices in dataset.eligible_by_episode:
        losses.append(float(F.binary_cross_entropy_with_logits(
            torch.from_numpy(logits[indices]), torch.as_tensor(dataset.labels[indices], dtype=torch.float32))))
    return float(np.mean(losses))


def score_metrics(logits, dataset, *, lower, upper):
    """报告两类误判、所有观测上的拒判比例及每条轨迹明细；不以拒判隐藏分母。"""
    y = dataset.labels
    p = torch.sigmoid(torch.from_numpy(logits)).numpy()
    held, empty = p >= upper, p <= lower
    clear = y >= 0
    predicted = p >= 0.5
    positives, negatives = y == 1, y == 0
    per_episode = []
    for i, episode in enumerate(dataset.episodes):
        ids = dataset.sequence_ids == i
        per_episode.append({
            "task": episode.metadata["task"],
            "episode": episode.metadata.get("episode"),
            "initial_state": episode.metadata.get("initial_state"),
            "frames": int(ids.sum()), "held_labels": int((ids & positives).sum()),
            "not_held_labels": int((ids & negatives).sum()), "gray_labels": int((ids & ~clear).sum()),
            "false_held": int((ids & negatives & held).sum()),
            "false_not_held": int((ids & positives & empty).sum()),
            "rejected": int((ids & ~held & ~empty).sum()),
            "false_held_at_half": int((ids & negatives & predicted).sum()),
            "false_not_held_at_half": int((ids & positives & ~predicted).sum()),
        })
    calibration = []
    for left in np.arange(0, 1, 0.1):
        ids = clear & (p >= left) & (p < left + 0.1 if left < 0.9 else p <= 1)
        if ids.any():
            calibration.append({"lower": float(left), "upper": float(min(1, left + 0.1)),
                                "count": int(ids.sum()), "mean_score": float(p[ids].mean()),
                                "held_fraction": float(y[ids].mean())})
    distributions = {}
    for name, ids in (("held", positives), ("not_held", negatives), ("gray", ~clear)):
        distributions[name] = {"count": int(ids.sum()), "score_quantiles": (
            dict(zip(("min", "p10", "median", "p90", "max"),
                     map(float, np.quantile(p[ids], [0, 0.1, 0.5, 0.9, 1])))) if ids.any() else {})}
    return {
        "equal_episode_bce": equal_episode_bce(logits, dataset),
        "frames": len(y), "clear_labels": int(clear.sum()), "held_labels": int(positives.sum()),
        "not_held_labels": int(negatives.sum()), "gray_labels": int((~clear).sum()),
        "example_thresholds_only": {"lower": lower, "upper": upper, "deployed": False},
        "all_frame_confident_count": int((held | empty).sum()),
        "all_frame_coverage": float((held | empty).mean()), "all_frame_rejection_rate": float((~held & ~empty).mean()),
        "clear_frame_rejection_rate": float((~held & ~empty)[clear].mean()),
        "false_held": int((negatives & held).sum()), "false_not_held": int((positives & empty).sum()),
        "false_held_rate_among_negative": float(held[negatives].mean()) if negatives.any() else None,
        "false_not_held_rate_among_positive": float(empty[positives].mean()) if positives.any() else None,
        "binary_accuracy_at_half": float((predicted[clear] == y[clear]).mean()),
        "brier_on_clear": float(np.mean((p[clear] - y[clear]) ** 2)),
        "episodes_with_false_held": sum(r["false_held"] > 0 for r in per_episode),
        "episodes_with_false_not_held": sum(r["false_not_held"] > 0 for r in per_episode),
        "per_episode": per_episode, "score_distributions": distributions, "calibration_deciles": calibration,
        "caution": "高度相关逐帧开发统计，不是独立试验成功率；灰区无明确真值，不计算其分类正确率。",
    }
