"""从已批准的成功示教建立联合生成样本，对齐历史、未来动作、目标帧和剩余步数。"""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from instruction import InstructionFeatures, encode_instructions
from route_one_subgoals import HISTORY_FRAMES, MAX_CHUNK_STEPS
from wm_data import STORE, TASK_INDEX, WindowSampler, build_sequences


LEARNING = Path(__file__).resolve().parents[1]
MANIFEST = LEARNING / "data/manifests/route-three-replays.csv"
REPLAY_FIELDS = ("split", "task", "episode", "name", "kind", "row", "length")


def replay_sequences(index, split, manifest=MANIFEST):
    """把成功示教白名单与缓存逐项核对，拒绝重复或不匹配记录并返回指定分区序列。"""
    if split not in {"train", "val"}:
        raise ValueError(f"Unknown joint generation split: {split!r}")
    by_episode = {
        (str(row["task"]), str(row["episode"])): row
        for row in index if row["kind"] == "replay" and row["split"] == split
    }
    selected = []
    seen = set()
    with Path(manifest).open(newline="", encoding="utf-8-sig") as stream:
        for record in csv.DictReader(stream):
            if record["split"] != split:
                continue
            episode = (record["task"], record["episode"])
            cached = by_episode.get(episode)
            if episode in seen or cached is None:
                raise ValueError(f"Duplicate or missing replay in {split}: {episode}")
            if any(record[field] != str(cached[field]) for field in REPLAY_FIELDS):
                raise ValueError(f"Replay manifest no longer matches cached frames: {episode}")
            if int(record["control_steps"]) != cached["length"] - 1:
                raise ValueError(f"Invalid number of cached actions: {episode}")
            selected.append(cached)
            seen.add(episode)
    if not selected:
        raise ValueError(f"No approved demonstration replays in {split}.")
    return build_sequences(selected, {split}, {"replay"})


def dual_view_store(recorded, sequences, normalizer, directory):
    """只为已批准的示教接上同帧腕部特征，校验两路来源、物理状态、动作和末帧。"""
    def digest(path):
        """核对相机特征、固定 PCA 和原示教清单的字节摘要。"""
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    root = Path(directory)
    protocol = json.loads((root / "protocol.json").read_text())
    checks = {"original_manifest_sha256": MANIFEST, "pca_sha256": STORE / "pca.npz",
              "compact_store_sha256": root / "wm_store.npz"}
    if (protocol["camera"] != "robot0_eye_in_hand" or protocol["normalizer"] != normalizer.state_dict()
            or any(protocol[key] != digest(file) for key, file in checks.items())):
        raise ValueError("腕部特征的相机、归一化、示教清单、PCA 或缓存摘要与本轮不符。")
    with (root / "wm_store_index.csv").open(encoding="utf-8-sig") as stream:
        index = list(csv.DictReader(stream))
    rows = []
    for sequence, wrist in zip(sequences, index, strict=True):
        meta = sequence["meta"]
        if (any(wrist[k] != str(meta[k]) for k in REPLAY_FIELDS if k != "row")
                or int(wrist["control_steps"]) != meta["length"] - 1):
            raise ValueError("腕部与固定视角的分区、轨迹或长度不同。")
        first = int(wrist["row"])
        rows.append(np.arange(first, first + meta["length"]))
    aligned = np.concatenate(rows)
    if (len(index) != protocol["episodes"] or not np.array_equal(aligned, np.arange(protocol["frames"]))):
        raise ValueError("腕部缓存存在缺帧、重复或乱序。")
    with np.load(root / "wm_store.npz", allow_pickle=False) as data:
        for key in ("states", "actions"):
            if not np.array_equal(recorded[key], data[key][aligned], equal_nan=True):
                raise ValueError(f"两路示教的 {key} 没有逐帧对齐。")
        wrist = data["feats"][aligned]
    fixed = recorded["feats"]
    if (wrist.shape != fixed.shape or not np.isfinite(wrist).all() or np.array_equal(fixed, wrist)):
        raise ValueError("腕部视觉特征缺失、无效或与固定相机重复。")
    # 同一行的前 16 格固定、后 16 格腕部。后续历史、目标、未来标签使用同一个索引。
    return dict(recorded, feats=np.concatenate((fixed, wrist), axis=1))


class JointWindowSampler(WindowSampler):
    """对齐历史观测与未来转移的联合生成采样器。"""

    def __init__(self, store, sequences, normalizer, *, history, future, device):
        """初始化历史与未来窗口，并为任务文字加载冻结的词向量和掩码。"""
        if history < 1 or future < 1:
            raise ValueError("History and future each need a positive number of steps.")
        super().__init__(store, sequences, normalizer, T=history + future, H=history, dev=device)

        task_config = yaml.safe_load((LEARNING / "configs/tasks.yaml").read_text(encoding="utf-8"))
        task_ids = sorted(TASK_INDEX, key=TASK_INDEX.get)
        sentences = [task_config["tasks"][task]["language_dataset"] for task in task_ids]
        instruction = encode_instructions(sentences)
        if not instruction.mask.any(dim=1).all():
            raise ValueError("Every task needs a nonempty instruction.")
        self.instruction = InstructionFeatures(instruction.tokens.to(device), instruction.mask.to(device))

    def batch(self, indices, *, future_slots=None):
        """返回对齐的历史观测、已执行动作和未来监督；动作 a[t] 对应执行后的视觉帧 t+1。"""
        size = None if future_slots is None else self.H + future_slots
        window = super().batch(indices, window_size=size)
        history = self.H
        tasks = window["task"]
        return {
            "history_features": window["feats"][:, :history],
            "history_states": window["states"][:, :history],
            "history_actions": window["actions"][:, :history - 1],
            "history_mask": window["rows"][:, :history] >= 0,
            "future_features": window["feats"][:, history:],
            "future_actions": window["actions"][:, history - 1:-1],
            "future_mask": window["trans_mask"][:, history - 1:-1],
            "instruction_tokens": self.instruction.tokens[tasks],
            "instruction_mask": self.instruction.mask[tasks],
            "task": tasks,
        }

class JointSubgoalSampler(JointWindowSampler):
    """为每个真实起点提供示教目标、剩余步数和联合流监督。"""

    def __init__(self, store, sequences, normalizer, *, subgoals, device):
        """校验目标索引和已批准示教，建立起点、目标行号、真实剩余步数及截断长度。"""
        super().__init__(
            store, sequences, normalizer,
            history=HISTORY_FRAMES, future=MAX_CHUNK_STEPS, device=device,
        )
        by_replay = {}
        for index, sequence in enumerate(sequences):
            meta = sequence["meta"]
            if not np.isfinite(store["actions"][sequence["rows"][:-1]]).all():
                raise ValueError(f"Replay {meta['episode']} has an invalid recorded action.")
            by_replay[meta["split"], str(meta["task"]), str(meta["episode"])] = index
        splits = {split for split, _, _ in by_replay}

        starts, goals, durations = [], [], []
        seen = set()
        with Path(subgoals).open(newline="", encoding="utf-8-sig") as source:
            for record in csv.DictReader(source):
                if record["split"] not in splits:
                    continue
                replay = (record["split"], record["task"], record["episode"])
                sequence_index = by_replay.get(replay)
                if sequence_index is None:
                    raise ValueError(f"Subgoal index refers to an unapproved replay: {replay}.")
                rows = sequences[sequence_index]["rows"]
                start = int(record["start_frame"])
                goal = int(record["goal_frame"])
                remaining = goal - start
                if (
                    int(record["replay_row"]) != sequences[sequence_index]["meta"]["row"]
                    or not 0 <= start < goal < len(rows)
                    or int(record["remaining_steps"]) != remaining
                    or int(record["chunk_steps"]) != min(remaining, MAX_CHUNK_STEPS)
                    or (replay, start) in seen
                ):
                    raise ValueError(f"Invalid or duplicate start/goal pair: {replay}, {start}, {goal}.")
                seen.add((replay, start))
                starts.append((sequence_index, start - self.H + 1))
                goals.append(rows[goal])
                durations.append(remaining)
        if not starts:
            raise ValueError("The selected split has no labelled subgoals.")
        self.windows = np.asarray(starts, dtype=np.int64)
        self.goal_rows = np.asarray(goals, dtype=np.int64)
        self.remaining_steps = np.asarray(durations, dtype=np.int64)
        self.chunk_steps = np.minimum(self.remaining_steps, MAX_CHUNK_STEPS)

    def batch(self, indices, *, packed=False):
        """按索引组装目标和联合生成监督，生成有效步掩码及一到三十二步／超过上限的类别标签。"""
        lengths = self.chunk_steps[indices]
        slots = int(lengths.max()) if packed else MAX_CHUNK_STEPS
        result = super().batch(indices, future_slots=slots)
        goal_rows = torch.as_tensor(self.goal_rows[indices], device=self.dev)
        remaining = torch.as_tensor(self.remaining_steps[indices], device=self.dev)
        chunk_steps = torch.as_tensor(lengths, device=self.dev)
        chunk_slots = torch.arange(slots, device=self.dev)
        valid = chunk_slots < chunk_steps[:, None]
        if not packed and (valid & ~result["future_mask"]).any():
            raise ValueError("A labelled chunk contains a missing demonstration transition.")

        result["goal_features"] = self.feats[goal_rows].float() / self.img_scale
        result["remaining_steps"] = remaining
        # 类别 0～31 对应 1～32 步，类别 32 表示超过 32 步。
        result["step_targets"] = (remaining - 1).clamp(max=MAX_CHUNK_STEPS)
        result["chunk_steps"] = chunk_steps
        result["future_mask"] = valid
        result["future_features"] = result["future_features"].masked_fill(~valid[..., None, None], 0)
        result["future_actions"] = result["future_actions"].masked_fill(~valid[..., None], 0)
        return result
