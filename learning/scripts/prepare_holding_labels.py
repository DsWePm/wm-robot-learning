"""按已批准因果规则为53条原示教制作独立判断器标签，核对摘要并保存覆盖统计，不删任何原动作。"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from holding_labels import causal_holding_labels
from collect_holding_contacts import file_digest, write_json


def prepare_labels(config, output):
    """校验53条证据与源文件摘要，分别保存训练／开发标签，不允许自动改变样本和阈值。"""
    evidence_dir = Path(config["data"]["evidence"])
    with (evidence_dir / "manifest.csv").open(encoding="utf-8-sig", newline="") as stream:
        records = list(csv.DictReader(stream))
    if Counter(row["split"] for row in records) != {"train": 43, "val": 10}:
        raise ValueError("本轮必须保留已批准的43训练／10开发示教。")
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in records:
        evidence_path = evidence_dir / row["file"]
        metadata_path = evidence_path.with_suffix(".json")
        metadata = json.loads(metadata_path.read_text())
        source = Path(metadata["source"])
        if (file_digest(evidence_path) != row["evidence_sha256"]
                or file_digest(source) != metadata["source_sha256"]
                or metadata["split"] != row["split"]):
            raise ValueError(f"取证文件或源录制变化：{evidence_path}")
        with np.load(evidence_path, allow_pickle=False) as archive:
            evidence = {key: archive[key] for key in archive.files}
        labels = causal_holding_labels(evidence, metadata, **{
            key: config["labels"][key] for key in ("confirmation_frames", "maximum_relative_span_m")})
        filename = evidence_path.name
        np.savez_compressed(output / filename, **labels)
        y = labels["labels"]
        counts = {name: int((y == value).sum()) for name, value in (("held", 1), ("not_held", 0), ("gray", -1))}
        if counts["held"] + counts["not_held"] == 0:
            raise ValueError(f"示教无明确标签，不能自动剔除：{row['file']}")
        result = {
            "split": row["split"], "task": int(row["task"]), "episode": int(row["episode"]),
            "frames": len(y), **counts, "file": filename,
            "evidence": str(evidence_path), "evidence_sha256": file_digest(evidence_path),
            "metadata_sha256": file_digest(metadata_path), "source": str(source),
            "source_sha256": metadata["source_sha256"], "labels_sha256": file_digest(output / filename),
            "reasons": dict(Counter(labels["reason"].tolist())),
        }
        rows.append(result)
    summary = {
        "rules": config["labels"],
        "causal": "t-2,t-1,t only; no future frame or action",
        "splits": {split: {
            "episodes": sum(r["split"] == split for r in rows),
            **{key: sum(r[key] for r in rows if r["split"] == split)
               for key in ("frames", "held", "not_held", "gray")},
        } for split in ("train", "val")},
        "rows": rows, "original_actions_removed": 0,
    }
    for split, counts in summary["splits"].items():
        if not counts["held"] or not counts["not_held"]:
            raise ValueError(f"{split}缺少一个训练类别，不能悄悄修改标签配方。")
    write_json(output / "manifest.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "rows"}, ensure_ascii=False, indent=2))
    return summary


def main():
    """读取固定正式配置，执行一次有版本目录的标签制作。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    prepare_labels(config, Path(config["data"]["labels"]))


if __name__ == "__main__":
    main()
