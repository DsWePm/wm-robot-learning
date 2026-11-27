"""将冻结腕部判断器在原53条示教上的因果分数接入联合训练窗口，不新增动作标签或拟合标准化。"""

import json
from pathlib import Path

import numpy as np
import torch

from holding_data import file_digest


class HoldingJointSampler:
    """包装原目标条件采样器，保持原训练起点／目标／未来动作，仅加入对齐的持物历史。"""

    def __init__(self, sampler, observations):
        """保存与原全局缓存行号一致的两维持物观测，不重新抽样或改变窗口。"""
        self.sampler = sampler
        self.observations = observations

    def __getattr__(self, name):
        """透传原采样器元信息，使原有效步加权和长度分组逻辑继续工作。"""
        return getattr(self.sampler, name)

    def __len__(self):
        """返回原来的有效训练窗口数。"""
        return len(self.sampler)

    def batch(self, indices, *, packed=False):
        """按原历史行号提取同帧[p,c]，左侧缺失历史补零，绝不读取未来行号。"""
        result = self.sampler.batch(indices, packed=packed)
        windows = torch.as_tensor(self.sampler.windows[indices], device=self.sampler.dev)
        local = windows[:, 1:2] + torch.arange(self.sampler.H, device=self.sampler.dev)[None]
        rows = self.sampler.R[windows[:, :1], local.clamp_min(0)].masked_fill(local < 0, -1)
        valid = rows >= 0
        if not torch.equal(valid, result["history_mask"]):
            raise ValueError("持物历史与主模型真实历史掩码不一致。")
        result["holding_history"] = self.observations[rows.clamp_min(0)] * valid[..., None]
        return result


def connect_holding_predictions(train, development, *, normalizer, holding_checkpoint, lower, upper):
    """按示教身份和帧号对齐既有best判断器分数，未使用物体真值或未来分类标签。"""
    if not 0 <= lower < upper <= 1:
        raise ValueError("必须显式提供合法的确定门槛。")
    path = Path(holding_checkpoint)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    if (config.get("camera") != "robot0_eye_in_hand" or checkpoint["epoch"] != checkpoint["best_epoch"]
            or checkpoint["snapshot"]["normalizer"] != normalizer.state_dict()):
        raise ValueError("判断器相机、最佳轮次或标准化与主模型不匹配。")
    manifest_path = Path(config["data"]["labels"]) / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source_by_split = {split: [row for row in manifest["rows"] if row["split"] == split]
                       for split in ("train", "val")}
    prediction_by_key = {}
    hashes = {str(path): file_digest(path), str(manifest_path): file_digest(manifest_path)}
    for split in ("train", "val"):
        source = path.parent / f"{split}-predictions.npz"
        hashes[str(source)] = file_digest(source)
        with np.load(source, allow_pickle=False) as z:
            logits, sequence_ids, frames = z["logits"], z["sequence_ids"], z["frame"]
        probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
        for index, meta in enumerate(source_by_split[split]):
            selected = np.flatnonzero(sequence_ids == index)
            if (len(selected) != meta["frames"] or
                    not np.array_equal(frames[selected], np.arange(meta["frames"]))):
                raise ValueError("腕部分数缓存缺帧或帧号错位。")
            key = split, meta["task"], meta["episode"]
            prediction_by_key[key] = probabilities[selected]
    values = torch.zeros((len(train.feats), 2), dtype=torch.float32, device=train.dev)
    used, counts = set(), {}
    for split, sampler in (("train", train), ("val", development)):
        for sequence in sampler.seqs:
            meta = sequence["meta"]
            key = split, int(meta["task"]), int(meta["episode"])
            if key in used or key not in prediction_by_key:
                raise ValueError("主模型与小判断器示教身份不匹配或重复。")
            used.add(key)
            p = prediction_by_key[key]
            if len(p) != len(sequence["rows"]):
                raise ValueError("主模型与小判断器的示教长度不一致。")
            certainty = ((p <= lower) | (p >= upper)).astype(np.float32)
            rows = torch.as_tensor(sequence["rows"], device=train.dev)
            values[rows] = torch.as_tensor(np.stack((p, certainty), axis=-1), device=train.dev)
        counts[split] = {"episodes": len(sampler.seqs), "windows": len(sampler)}
    if used != set(prediction_by_key):
        raise ValueError("分数缓存中的示教未全部按原分区使用。")
    snapshot = {"holding_source_sha256": hashes, "counts": counts, "lower": lower, "upper": upper,
                "holding_labels_or_object_truth_in_history": False, "new_action_labels": 0}
    return HoldingJointSampler(train, values), HoldingJointSampler(development, values), snapshot
