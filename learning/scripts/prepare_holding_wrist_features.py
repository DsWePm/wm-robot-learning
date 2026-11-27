"""用冻结ResNet18与原PCA编码已对齐腕部画面，构建同53条示教的紧凑缓存，保持标签、动作和标准化不变。"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
import encode_features as ef
from holding_data import file_digest, load_baseline, write_json
from holding_observation import freeze_reused_models
from run_grasp_policy_pilot import Observer
from run_monitor import RunLogger


@torch.inference_mode()
def raw_spatial_features(observer, images):
    """完全沿用现有编码顺序与两次float16舍入，返回标准化前16×128特征，不重新拟合PCA。"""
    images = torch.as_tensor(images).permute(0, 3, 1, 2)
    raw = observer.encoder(ef.preprocess(images, ef.DEFAULT_SIZE).to(observer.dev)).reshape(len(images), 512, 16)
    cells = raw.transpose(1, 2).half().float()
    return ((cells - observer.mean) @ observer.components).half()


def prepare(config, config_path, output, device):
    """原轨迹键逐项相同，仅重新排列紧凑缓存行号；行号变化不代表数据划分或动作变化。"""
    root = Path(config["wrist_collection"])
    collection = json.loads((root / "manifest.json").read_text())
    if not collection["all_exact"] or collection["episodes"] != 63 or collection["frames"] != 7480:
        raise ValueError("腕部画面必须先按同53＋10条完整轨迹全部精确对齐。")
    by_episode = {(r["task"], r["episode"]): r for r in collection["rows"] if r["kind"] == "demonstrations"}
    with Path(config["original_replay_manifest"]).open(encoding="utf-8-sig", newline="") as stream:
        original = list(csv.DictReader(stream))
    if {(int(r["task"]), int(r["episode"])) for r in original} != set(by_episode):
        raise ValueError("腕部与固定视角的示教集合不同。")
    # 新腕部录制有自己的元数据摘要，同时保留旧固定视角的完整来源。
    contact_root = Path(config["challenge"]["evidence"])
    contact_manifest = json.loads((contact_root / "manifest.json").read_text())
    for record in contact_manifest["rows"]:
        record["original_fixed_view_source_metadata_sha256"] = record["source_metadata_sha256"]
        record["source_metadata_sha256"] = file_digest(Path(record["source"]).with_suffix(".json"))
        write_json(contact_root / Path(record["file"]).with_suffix(".json"), record)
    write_json(contact_root / "manifest.json", contact_manifest)
    output.mkdir(parents=True, exist_ok=False)
    normalizer = load_baseline(config)
    observer = Observer(normalizer, device)
    freeze_reused_models(observer.encoder)
    monitor = RunLogger("holding-camera/wrist-features-20261126", 53, unit="条示教", group="持物判断器数据",
                        meta={"output": str(output), "camera": "robot0_eye_in_hand", "frozen_encoder": True})
    features, states, actions, rows, offset = [], [], [], [], 0
    try:
        for number, row in enumerate(original, 1):
            record = by_episode[int(row["task"]), int(row["episode"])]
            path = Path(record["source"])
            if file_digest(path) != record["source_sha256"]:
                raise ValueError("腕部原图像摘要变化。")
            with np.load(path, allow_pickle=False) as z:
                images, state, action = z["images"], z["states"], z["actions"]
            encoded = []
            for start in range(0, len(images), 32):
                raw = raw_spatial_features(observer, images[start:start+32])
                if number == 1 and start == 0:
                    existing, _ = observer.features(images[start:start+32], state[start:start+32])
                    torch.testing.assert_close(raw.float() / normalizer.img_scale, existing[0], rtol=0, atol=0)
                encoded.append(raw.cpu().numpy())
            features.append(np.concatenate(encoded))
            states.append(state.astype(np.float32))
            actions.append(np.concatenate((action.astype(np.float32), np.full((1, 7), np.nan, dtype=np.float32))))
            updated = dict(row); updated["row"] = str(offset)
            rows.append(updated); offset += len(images)
            monitor.progress(number)
            print(f"Wrist encoded {number}/53 {record['file']}", flush=True)
        np.savez_compressed(output / "wm_store.npz", feats=np.concatenate(features),
                            states=np.concatenate(states), actions=np.concatenate(actions))
        for filename in ("wm_store_index.csv", "replays.csv"):
            with (output / filename).open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader(); writer.writerows(rows)
        summary = {
            "episodes": len(rows), "frames": offset, "camera": "robot0_eye_in_hand",
            "same_original_episode_keys_and_splits": True, "labels_changed": False, "normalizer_fitted": False,
            "normalizer": normalizer.state_dict(), "encoder_requires_grad": any(p.requires_grad for p in observer.encoder.parameters()),
            "source_sha256": file_digest(Path(__file__)), "config_sha256": file_digest(config_path),
            "original_manifest_sha256": file_digest(config["original_replay_manifest"]),
            "pca_sha256": file_digest(LEARNING.parent / "wm-robot-lab/data/wm_features/pca.npz"),
            "wrist_collection_manifest_sha256": file_digest(root / "manifest.json"),
            "compact_store_sha256": file_digest(output / "wm_store.npz"),
        }
        write_json(output / "protocol.json", summary)
        monitor.finish("done", summary=summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except BaseException as error:
        write_json(output / "error.json", {"error": str(error)})
        monitor.finish("failed", summary={"error": str(error)})
        raise


def main():
    """读取腕部对照配置，缓存原53示教新视角，不提前编码挑战来选择权重。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    torch.set_num_threads(1)
    prepare(config, args.config, Path(config["data"]["features"]), args.device)


if __name__ == "__main__":
    main()
