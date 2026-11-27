"""独立核对腕部与固定相机的53条示教、标签、状态、动作和标准化完全相同，只允许视觉特征变化。"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from holding_data import HoldingDataset, file_digest, load_baseline, load_demo_episodes, write_json


def audit():
    """逐项比较两个正式配置的数据，拒绝分区、目标标签、物理历史或训练数字的任何差异。"""
    fixed = yaml.safe_load((LEARNING / "configs/holding-judge.yaml").read_text())
    wrist = yaml.safe_load((LEARNING / "configs/holding-judge-wrist.yaml").read_text())
    for section in ("labels", "network", "train", "baseline", "report", "control"):
        if fixed[section] != wrist[section]:
            raise ValueError(f"相机对照的{section}不应变化。")
    first, second = load_demo_episodes(fixed), load_demo_episodes(wrist)
    nf, nw = load_baseline(fixed), load_baseline(wrist)
    if nf.state_dict() != nw.state_dict():
        raise ValueError("相机对照不得重新拟合标准化。")
    counts = {}
    for split in ("train", "val"):
        a, b = first[split], second[split]
        if len(a) != len(b):
            raise ValueError("两个视角示教数不同。")
        changed = 0
        for front, hand in zip(a, b):
            if any(front.metadata[k] != hand.metadata[k] for k in ("split", "task", "episode")):
                raise ValueError("两个视角的示教顺序或划分不同。")
            for field in ("states", "actions", "labels", "reasons"):
                if not np.array_equal(getattr(front, field), getattr(hand, field)):
                    raise ValueError(f"两个视角的{field}发生变化。")
            if front.features.shape != hand.features.shape or hand.features.dtype != np.float16:
                raise ValueError("腕部特征形状或量化方式与原来不同。")
            changed += int(not np.array_equal(front.features, hand.features))
        if changed != len(a):
            raise ValueError("有腕部轨迹未实际更换相机特征。")
        front_data, hand_data = HoldingDataset(a, nf, "cpu"), HoldingDataset(b, nw, "cpu")
        ids = np.r_[0, 1, 7, len(front_data.labels)-1]
        left, right = front_data.observation(ids), hand_data.observation(ids)
        for k in (1, 2, 3):
            torch.testing.assert_close(left[k], right[k], rtol=0, atol=0)
        counts[split] = {"episodes": len(a), "frames": len(front_data.labels), "different_visual_episodes": changed,
                         "states_actions_labels_equal": True, "robot_action_history_equal": True}
    feature_protocol = json.loads((Path(wrist["data"]["features"]) / "protocol.json").read_text())
    if feature_protocol["encoder_requires_grad"] or feature_protocol["normalizer_fitted"]:
        raise ValueError("腕部编码器或标准化被意外拟合。")
    result = {"passed": True, "counts": counts, "same_labels_rules_network_train_normalizer": True,
              "camera": "robot0_eye_in_hand", "original_labels_manifest_sha256":
              file_digest(Path(fixed["data"]["labels"]) / "manifest.json"),
              "scope": "same 43 train, 10 development, ten challenge traces; camera only"}
    output = Path(wrist["wrist_collection"]) / "data-audit.json"
    write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    audit()
