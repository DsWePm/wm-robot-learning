"""接入经过验收的补抓教材：旧错误动作只保留为历史，只有老师动作参与目标、步数与联合流监督。"""

import csv
from pathlib import Path

import numpy as np
import torch

from holding_data import file_digest
from holding_joint_data import HoldingJointSampler
from joint_data import JointSubgoalSampler
from wm_data import TASK_INDEX


def check_supervised_windows(sampler, masks):
    """逐窗核对起点到目标之间全部动作均获准监督，且每个老师动作恰好有一个训练起点。"""
    used = [set() for _ in sampler.seqs]
    for (sequence, history_start), remaining in zip(sampler.windows, sampler.remaining_steps):
        start = int(history_start + sampler.H - 1)
        stop = start + int(remaining)
        mask = masks[int(sequence)]
        if not 0 <= start < stop <= len(mask) or not mask[start:stop].all():
            raise ValueError("补抓窗口混入旧错误动作、越界动作或未批准动作。")
        if start in used[int(sequence)]:
            raise ValueError("同一补抓动作被重复列为训练起点。")
        used[int(sequence)].add(start)
    for indices, mask in zip(used, masks):
        if indices != set(np.flatnonzero(mask).tolist()):
            raise ValueError("老师动作监督没有完整覆盖；松爪与撤离尾段也必须保留。")


def load_recovery_sampler(directory, normalizer, device, *, lower, upper):
    """读取独立缓存与唯一现场身份；仿真真值文件不在此函数的读取范围内。"""
    import json
    directory = Path(directory)
    protocol = json.loads((directory / "protocol.json").read_text())
    if protocol["normalizer"] != normalizer.state_dict():
        raise ValueError("补抓缓存与9000次基线的标准化不同。")
    if (protocol["lower"], protocol["upper"]) != (lower, upper):
        raise ValueError("缓存持物确定标记门槛与本轮配置不同。")
    for name, expected in protocol["artifacts_sha256"].items():
        if file_digest(directory / name) != expected:
            raise ValueError(f"补抓缓存摘要变化：{name}")
    with (directory / "sequences.csv").open(encoding="utf-8", newline="") as stream:
        records = list(csv.DictReader(stream))
    with np.load(directory / "training-observations.npz", allow_pickle=False) as saved:
        allowed = {"feats", "states", "actions", "supervision_mask", "holding"}
        if set(saved.files) != allowed:
            raise ValueError("训练缓存含未约定字段；禁止把仿真真值传入模型。")
        store = {key: saved[key] for key in saved.files}
    sequences, masks, seen = [], [], set()
    for record in records:
        if record["case_id"] in seen or record["episode"] != record["case_id"]:
            raise ValueError("恢复现场必须使用唯一case_id，不能按原episode合并不同失败分支。")
        seen.add(record["case_id"])
        offset, length = int(record["row"]), int(record["length"])
        rows = np.arange(offset, offset + length)
        mask = store["supervision_mask"][rows[:-1]]
        meta = {**record, "row": offset, "length": length, "task": int(record["task"])}
        sequences.append({"rows": rows, "intent": np.r_[mask, False],
                          "task": TASK_INDEX[meta["task"]], "meta": meta, "branch_t": None})
        masks.append(mask)
    sampler = JointSubgoalSampler(store, sequences, normalizer,
                                  subgoals=directory / "subgoals.csv", device=device)
    check_supervised_windows(sampler, masks)
    probabilities = store["holding"]
    if (probabilities.shape != (len(store["feats"]), 2) or not np.isfinite(probabilities).all()
            or not ((probabilities[:, 0] >= 0) & (probabilities[:, 0] <= 1)).all()
            or not np.isin(probabilities[:, 1], [0, 1]).all()):
        raise ValueError("持物输入必须是同帧概率及二值确定标记。")
    return HoldingJointSampler(sampler, torch.as_tensor(probabilities, device=device)), protocol


class CombinedTrainingSampler:
    """把正常示教与补抓示教组成一个窗口池，保持原窗口内容不变，并支持长度分组。"""

    def __init__(self, normal, recovery):
        """保留两个独立缓存，合并窗口索引；不同分支不会共享历史或跨轨迹取动作。"""
        self.samplers = (normal, recovery)
        self.boundary = len(normal)
        self.dev = normal.dev
        self.instruction = normal.instruction
        self.seqs = normal.seqs + recovery.seqs
        self.chunk_steps = np.concatenate([normal.chunk_steps, recovery.chunk_steps])
        self.remaining_steps = np.concatenate([normal.remaining_steps, recovery.remaining_steps])

    def __len__(self):
        """返回两个获准窗口池的总起点数，不改变每条轨迹的权重或复制稀少样本。"""
        return len(self.chunk_steps)

    def batch(self, indices, *, packed=False):
        """分别取样后恢复请求顺序；变长未来补零到本批最大长度，不改变有效步掩码。"""
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if len(indices) == 0 or (indices < 0).any() or (indices >= len(self)).any():
            raise ValueError("联合窗口索引为空或越界。")
        positions, batches = [], []
        for group, sampler in enumerate(self.samplers):
            selected = np.flatnonzero((indices >= self.boundary) == bool(group))
            if len(selected):
                local = indices[selected] - (self.boundary if group else 0)
                positions.append(selected)
                batches.append(sampler.batch(local, packed=packed))
        if len(batches) == 1:
            return batches[0]
        slots = max(batch["future_mask"].shape[1] for batch in batches)
        for batch in batches:
            for name in ("future_features", "future_actions", "future_mask"):
                value = batch[name]
                if value.shape[1] < slots:
                    padded = value.new_zeros((len(value), slots, *value.shape[2:]))
                    padded[:, :value.shape[1]] = value
                    batch[name] = padded
        inverse = torch.as_tensor(np.argsort(np.concatenate(positions)), device=self.dev)
        return {name: torch.cat([batch[name] for batch in batches], dim=0)[inverse]
                for name in batches[0]}


def attach_recovery(normal, development, normalizer, config):
    """按明确配置附加补抓窗口；原10条开发验证与旧43条训练窗口逐值保持原样。"""
    recovery, protocol = load_recovery_sampler(config["data"]["recovery_prepared"], normalizer,
                                               normal.dev, lower=config["holding"]["lower"],
                                               upper=config["holding"]["upper"])
    for key in ("baseline_sha256", "holding_sha256"):
        expected = config["baseline" if key.startswith("baseline") else "holding"]["sha256"]
        if protocol[key] != expected:
            raise ValueError("补抓缓存来源权重与待确认的本轮配置不一致。")
    combined = CombinedTrainingSampler(normal, recovery)
    if len(combined) != config["data"]["expected_combined_train_windows"]:
        raise ValueError("合并训练窗口数与本轮配置不一致。")
    snapshot = {"normal_episodes": len(normal.seqs), "recovery_episodes": len(recovery.seqs),
                "normal_windows": len(normal), "recovery_windows": len(recovery),
                "new_action_labels": protocol["teacher_actions"],
                "recovery_protocol_sha256": file_digest(Path(config["data"]["recovery_prepared"]) / "protocol.json"),
                "recovery_protocol": protocol, "sampling": config["data"]["sampling"]}
    if snapshot["sampling"] != "uniform_over_eligible_windows":
        raise ValueError("本入口仅实现明确列出的全体合格窗口均匀抽样，不隐式添加类别平衡。")
    return combined, development, snapshot
