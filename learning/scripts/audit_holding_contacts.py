"""独立核对接触补采的完整覆盖、原轨迹对齐、稀疏接触索引与源文件摘要；不制作持物标签或训练。"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from holding_contact import FingerContactGroups, finger_contact_flags


def digest(path):
    """流式核对原录制和新证据文件，确认没有被静默替换。"""
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def rows(path):
    """读取分区与逐示教索引，不重排或修改任何正式训练清单。"""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))



def replay_ids(table):
    """按分区、任务与示教编号核对集合，避免训练验证混入或重复记录。"""
    return {(row["split"], int(row["task"]), int(row["episode"])) for row in table}


def audit_replay(directory, row):
    """逐帧复算保存的接触，并独立核对原动作、状态与成功标记完全一致。"""
    path = directory / row["file"]
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert digest(path) == row["evidence_sha256"]
    assert digest(Path(metadata["source"])) == metadata["source_sha256"] == row["source_sha256"]
    groups = FingerContactGroups(**{key: frozenset(value) for key, value in metadata["geometry_ids"].items()})
    with np.load(path, allow_pickle=False) as data, np.load(metadata["source"], allow_pickle=False) as source:
        frames = len(data["states"])
        assert frames == int(row["frames"]) == metadata["frames"]
        assert len(data["actions"]) == frames - 1 == int(row["actions"])
        for key in ("states", "objects", "success", "actions", "obj_keys"):
            np.testing.assert_array_equal(data[key], source[key])
        np.testing.assert_array_equal(data["observation_frame"], np.arange(frames))
        np.testing.assert_array_equal(data["previous_action_index"], np.arange(frames) - 1)
        np.testing.assert_array_equal(data["actual_gripper_width_m"], abs(data["states"][:, 6] - data["states"][:, 7]))
        names = data["geom_names"].tolist()
        for key, ids in metadata["geometry_ids"].items():
            assert {names[i] for i in ids} == set(metadata["geometry_groups"][key])
        pairs = data["target_contact_geom_pairs"]
        offsets = data["contact_offsets"]
        assert pairs.shape[1:] == (2,)
        assert offsets.shape == (frames + 1,) and offsets[0] == 0 and offsets[-1] == len(pairs)
        assert np.all(np.diff(offsets) >= 0)
        assert data["target_contact_distance_m"].shape == (len(pairs),)
        assert data["target_contact_position_m"].shape == (len(pairs), 3)
        assert all(np.isfinite(data[key]).all() for key in
                   ("states", "objects", "actions", "target_contact_distance_m", "target_contact_position_m"))
        if len(pairs):
            assert pairs.min() >= 0 and pairs.max() < len(names)
            assert all(first in groups.target or second in groups.target for first, second in pairs)
        for frame in range(frames):
            current = pairs[offsets[frame]:offsets[frame + 1]]
            flags = finger_contact_flags(current, groups)
            for key, flag in flags.items():
                assert data[key].dtype == np.bool_ and data[key].shape == (frames,)
                assert bool(data[key][frame]) == flag
            assert bool(data["suite_both_pad_contact"][frame]) == flags["both_pads_contact"]
        assert not {"held", "holding_label", "label", "holding_class"} & set(data.files)
        left, right = data["left_pad_contact"], data["right_pad_contact"]
        result = {
            "split": row["split"], "task": int(row["task"]), "episode": int(row["episode"]),
            "observations": frames, "actions": frames - 1, "robot_objects_success_actions_exact": True,
            "no_pad_contact": int((~left & ~right).sum()),
            "left_pad_only": int((left & ~right).sum()),
            "right_pad_only": int((~left & right).sum()),
            "both_pad_contact": int((left & right).sum()),
            "both_entire_fingers_contact": int((data["left_finger_contact"] & data["right_finger_contact"]).sum()),
            "target_contact_points": len(pairs),
        }
        assert result["no_pad_contact"] + result["left_pad_only"] + result["right_pad_only"] + result["both_pad_contact"] == frames
        assert result["both_pad_contact"] == int(row["both_pad_frames"])
    return result


def main():
    """在采集完成后检查全部53条证据，输出分区统计与逐条审计，不评价模型成功率。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    protocol = json.loads((args.data / "protocol.json").read_text())
    summary = json.loads((args.data / "summary.json").read_text())
    assert summary["processed"] == summary["aligned_replays"] == summary["expected"] == 53
    assert summary["quarantined_replays"] == 0
    assert digest(Path(protocol["manifest"])) == protocol["manifest_sha256"]
    assert digest(Path(protocol["origins"])) == protocol["origins_sha256"]
    current = rows(args.data / "manifest.csv")
    expected = rows(Path(protocol["manifest"]))
    assert len(current) == len(replay_ids(current)) == 53
    assert replay_ids(current) == replay_ids(expected)
    results = [audit_replay(args.data, row) for row in current]
    splits = {}
    for split in ("train", "val"):
        selected = [row for row in results if row["split"] == split]
        splits[split] = {"replays": len(selected)}
        for key in ("observations", "actions", "no_pad_contact", "left_pad_only", "right_pad_only",
                    "both_pad_contact", "both_entire_fingers_contact", "target_contact_points"):
            splits[split][key] = sum(row[key] for row in selected)
    assert splits["train"]["replays"] == 43 and splits["val"]["replays"] == 10
    assert sum(row["observations"] for row in results) == summary["aligned_frames"]
    assert sum(row["actions"] for row in results) == summary["aligned_actions"]
    for relative, expected_hash in protocol["source_sha256"].items():
        assert digest(LEARNING.parent / relative) == expected_hash
    audit = {
        "all_53_replays_verified": True, "all_observations_exact": True,
        "raw_contact_index_and_geometry_verified": True, "source_hashes_verified": True,
        "splits": splits, "replays": results, "holding_labels_generated": False,
        "new_independent_demonstrations": 0, "neural_network_trained": False,
        "interpretation": "这些是接触事实统计，不是拿着类别数或判断器准确率。",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2) + chr(10))
    with (args.out / "frame-coverage.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(json.dumps({"verified_replays": 53, "splits": splits, "labels_generated": False,
                      "training_started": False}, ensure_ascii=False))


if __name__ == "__main__":
    main()
