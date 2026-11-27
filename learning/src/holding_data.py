"""为持物判断器读取已隔离的缓存与标签，按八帧真实历史组装输入，标准化直接复用9000次权重。"""

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from holding_observation import prepare_holding_observation
from wm_data import Normalizer


def file_digest(path):
    """流式计算输入文件摘要，避免把大特征缓存一次读入第二份内存。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """原子写入有限数值JSON，避免网站读到未完成文件。"""
    path = Path(path)
    draft = path.with_suffix(path.suffix + ".tmp")
    draft.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + chr(10), encoding="utf-8")
    draft.replace(path)


@dataclass
class HoldingEpisode:
    """一条轨迹的观测缓存与单独标签；仿真位置和接触不进入网络数组。"""

    features: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    labels: np.ndarray
    reasons: np.ndarray
    metadata: dict
    features_normalized: bool = False


def load_baseline(config):
    """只恢复9000次标准化并核对固定摘要，不实例化或更新主网络。"""
    path = Path(config["baseline"]["checkpoint"])
    if file_digest(path) != config["baseline"]["sha256"]:
        raise ValueError("9000次基线摘要变化。")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if checkpoint["step"] != 9000:
        raise ValueError("持物判断器必须复用已确认的9000次基线。")
    return Normalizer.from_state_dict(checkpoint["normalizer"])


def load_demo_episodes(config):
    """只读取53条原示教对应缓存，验证证据与标签版本，保持整条示教的训练／开发隔离。"""
    feature_dir = Path(config["data"]["features"])
    with (feature_dir / "wm_store_index.csv").open(encoding="utf-8-sig", newline="") as stream:
        index = {(int(r["task"]), int(r["episode"]), r["name"]): r for r in csv.DictReader(stream)}
    labels_dir = Path(config["data"]["labels"])
    label_manifest = json.loads((labels_dir / "manifest.json").read_text())
    with Path(config["data"]["manifest"]).open(encoding="utf-8-sig", newline="") as stream:
        approved = {(int(r["task"]), int(r["episode"])): r for r in csv.DictReader(stream)}
    if len(approved) != 53 or len(label_manifest["rows"]) != 53:
        raise ValueError("原示教数量改变，不能自动扩缩样本。")
    with np.load(feature_dir / "wm_store.npz", allow_pickle=False) as archive:
        store = {key: archive[key] for key in ("feats", "states", "actions")}
    episodes = {"train": [], "val": []}
    seen = set()
    for record in label_manifest["rows"]:
        key = record["task"], record["episode"]
        if key in seen or key not in approved:
            raise ValueError("标签与已批准白名单重复或不一致。")
        seen.add(key)
        source = approved[key]
        cached = index[key[0], key[1], "replay"]
        if any(str(source[field]) != str(cached[field]) for field in
               ("split", "task", "episode", "name", "kind", "row", "length")):
            raise ValueError(f"特征缓存与原示教清单不一致：{key}")
        if record["split"] != source["split"]:
            raise ValueError("禁止在训练与开发分区之间移动示教。")
        path = labels_dir / record["file"]
        if file_digest(path) != record["labels_sha256"]:
            raise ValueError("持物标签发生变化。")
        if file_digest(record["evidence"]) != record["evidence_sha256"]:
            raise ValueError("标签对应的接触证据发生变化。")
        length, start = int(cached["length"]), int(cached["row"])
        with np.load(path, allow_pickle=False) as z:
            labels, reasons = z["labels"].copy(), z["reason"].copy()
        if len(labels) != length:
            raise ValueError("标签和缓存帧数不同。")
        features = store["feats"][start:start + length].copy()
        states = store["states"][start:start + length].copy()
        actions = store["actions"][start:start + length - 1].copy()
        with np.load(record["evidence"], allow_pickle=False) as z:
            if not np.array_equal(states, z["states"].astype(states.dtype)) or not np.array_equal(
                    actions, z["actions"].astype(actions.dtype)):
                raise ValueError(f"缓存状态或动作与原接触证据错位：{key}")
        episodes[record["split"]].append(HoldingEpisode(features, states, actions, labels, reasons, record))
    if {k: len(v) for k, v in episodes.items()} != {"train": 43, "val": 10}:
        raise ValueError("未保持43训练／10开发示教。")
    return episodes


class HoldingDataset:
    """仅缓存观测张量；标签保存在单独数组中，输入函数不读取标签、原因或真值。"""

    def __init__(self, episodes, normalizer, device):
        """标准化每条原观测，并建立逐帧索引与逐示教合格窗口列表。"""
        self.episodes, self.device = episodes, device
        self.lengths = np.asarray([len(e.labels) for e in episodes], dtype=np.int64)
        starts = np.r_[0, self.lengths.cumsum()[:-1]]
        self.starts = torch.as_tensor(starts, device=device)
        self.sequence_ids = np.repeat(np.arange(len(episodes)), self.lengths)
        self.frames = np.concatenate([np.arange(n) for n in self.lengths])
        self.labels = np.concatenate([e.labels for e in episodes])
        self.reasons = np.concatenate([e.reasons for e in episodes])
        self.eligible_by_episode = [np.flatnonzero((self.sequence_ids == i) & (self.labels >= 0))
                                    for i in range(len(episodes))]
        if any(len(ids) == 0 for ids in self.eligible_by_episode):
            raise ValueError("存在没有明确标签的示教，不能自动删除。")
        nt = normalizer.to_torch(device)
        visual = [e.features.astype(np.float32) if e.features_normalized
                  else e.features.astype(np.float32) / normalizer.img_scale for e in episodes]
        self.features = torch.as_tensor(np.concatenate(visual), device=device)
        self.states = (torch.as_tensor(np.concatenate([e.states for e in episodes]),
                                       dtype=torch.float32, device=device) - nt["s_mean"]) / nt["s_std"]
        padded_actions = np.concatenate([np.concatenate((e.actions, np.zeros((1, 7), dtype=e.actions.dtype)))
                                         for e in episodes])
        self.actions = (torch.as_tensor(padded_actions, dtype=torch.float32, device=device)
                        - nt["a_mean"]) / nt["a_std"]
        if not all(torch.isfinite(value).all() for value in (self.features, self.states, self.actions)):
            raise ValueError("输入缓存含非有限数值，不能自动清洗。")

    def observation(self, indices):
        """对每个当前帧只取过去七帧及当前帧，左侧补零，a[t]永远不进入观测t。"""
        indices = np.asarray(indices, dtype=np.int64)
        sequence = torch.as_tensor(self.sequence_ids[indices], device=self.device)
        current = torch.as_tensor(self.frames[indices], device=self.device)
        local = current[:, None] - 7 + torch.arange(8, device=self.device)[None]
        valid = local >= 0
        rows = self.starts[sequence, None] + local.clamp_min(0)
        visual = self.features[rows] * valid[..., None, None]
        robot = self.states[rows] * valid[..., None]
        transition_valid = valid[:, :-1] & valid[:, 1:]
        actions = self.actions[rows[:, :-1]] * transition_valid[..., None]
        return prepare_holding_observation(history_features=visual, history_states=robot,
                                           history_actions=actions, history_mask=valid)

    def draw_epoch(self, generator):
        """按批准的等示教方式有放回抽N次；N为全部明确标签数，不强行平衡类别。"""
        count = sum(map(len, self.eligible_by_episode))
        episodes = generator.integers(0, len(self.episodes), size=count)
        result = np.empty(count, dtype=np.int64)
        for i, choices in enumerate(self.eligible_by_episode):
            mask = episodes == i
            result[mask] = generator.choice(choices, size=int(mask.sum()), replace=True)
        return result
