"""在模型选择完成后检查既有9000次10回合，冻结相机编码并保存逐帧判断，不重训、不调门槛或接管控制。"""

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from holding_data import HoldingDataset, HoldingEpisode, file_digest, load_baseline, write_json
from holding_judge import HoldingJudge, classify_scores
from holding_labels import causal_holding_labels
from holding_metrics import predict_logits, score_metrics
from holding_observation import freeze_reused_models
from run_monitor import RunLogger
from run_grasp_policy_pilot import Observer


def load_finished_judge(model_dir, device):
    """严格加载开发示教BCE选出的best，小判断器选择阶段必须已经结束。"""
    summary = json.loads((model_dir / "summary.json").read_text())
    checkpoint = torch.load(model_dir / "best.pt", map_location=device, weights_only=False)
    if checkpoint["epoch"] != summary["best_epoch"] or summary["challenge_used_for_selection"]:
        raise ValueError("只能评估与已完成选择记录相符的独立best。")
    config = checkpoint["config"]
    for filename, digest in checkpoint["snapshot"]["source_sha256"].items():
        if file_digest(filename) != digest:
            raise ValueError(f"判断器源码已变化，不能冒用同一实现：{filename}")
    network = {key: config["network"][key] for key in
               ("projection_width", "hidden_width", "classifier_width", "dropout")}
    model = HoldingJudge(**network).to(device)
    model.load_state_dict(checkpoint["model"])
    freeze_reused_models(model)
    return model, config, summary


def prepare_challenge(record, evidence_dir, observer, output):
    """从保存的原图像制作冻结特征，物体状态和接触只用于离线标签，绝不拼入输入。"""
    evidence_path = evidence_dir / record["file"]
    metadata_path = evidence_path.with_suffix(".json")
    metadata = json.loads(metadata_path.read_text())
    source = Path(metadata["source"])
    if (file_digest(source) != metadata["source_sha256"]
            or file_digest(evidence_path) != record["evidence_sha256"]):
        raise ValueError("挑战原轨迹或补接触文件摘要变化。")
    with np.load(evidence_path, allow_pickle=False) as z:
        evidence = {key: z[key] for key in z.files}
    labels = causal_holding_labels(evidence, metadata)
    with np.load(source, allow_pickle=False) as z:
        images = z["images"]
        states, actions = z["states"], z["actions"]
    if not np.array_equal(states, evidence["states"]) or not np.array_equal(actions, evidence["actions"]):
        raise ValueError("补接触状态与原相机轨迹不一致。")
    visual = []
    for start in range(0, len(states), 32):
        features, _ = observer.features(images[start:start + 32], states[start:start + 32])
        visual.append(features[0].cpu().numpy())
    features = np.concatenate(visual)
    stem = evidence_path.stem
    np.savez_compressed(output / (stem + ".features.npz"), normalized_features=features)
    np.savez_compressed(output / (stem + ".labels.npz"), **labels)
    return HoldingEpisode(features, states, actions, labels["labels"], labels["reason"], metadata, True), labels


def save_predictions(output, dataset, logits, evidence_by_episode):
    """写逐帧分数及审计接触；CSV真值仅供人核验，不返回给生成或控制网络。"""
    probabilities = torch.sigmoid(torch.from_numpy(logits)).numpy()
    states = classify_scores(probabilities, lower=0.1, upper=0.9)
    for i, episode in enumerate(dataset.episodes):
        selected = np.flatnonzero(dataset.sequence_ids == i)
        stem = Path(episode.metadata["file"]).stem
        evidence = evidence_by_episode[i]
        with (output / (stem + ".predictions.csv")).open("w", encoding="utf-8-sig", newline="") as stream:
            fields = ["frame", "holding_score", "example_decision", "label", "reason", "any_gripper_contact",
                      "both_fingers_contact", "outside_contact", "three_frame_relative_span_m"]
            writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
            for frame, index in enumerate(selected):
                span = evidence["three_frame_span_m"][frame]
                writer.writerow({
                    "frame": frame, "holding_score": float(probabilities[index]),
                    "example_decision": states[index].value, "label": int(dataset.labels[index]),
                    "reason": str(dataset.reasons[index]),
                    "any_gripper_contact": bool(evidence["any_gripper_contact"][frame]),
                    "both_fingers_contact": bool(evidence["both_fingers_contact"][frame]),
                    "outside_contact": bool(evidence["outside_contact"][frame]),
                    "three_frame_relative_span_m": float(span) if np.isfinite(span) else "",
                })
    np.savez_compressed(output / "predictions.npz", logits=logits, probabilities=probabilities,
                        labels=dataset.labels, frame=dataset.frames, sequence_ids=dataset.sequence_ids)


def main():
    """对固定10回合逐帧检查，原始分数与示例0.1／0.9门槛均公开，最终部署门槛仍未选择。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, config, training = load_finished_judge(args.model_run, args.device)
    evidence_dir = Path(config["challenge"]["evidence"])
    manifest = json.loads((evidence_dir / "manifest.json").read_text())
    if manifest["episodes"] != 10 or not manifest["all_exact"]:
        raise ValueError("开发挑战补接触必须全部完成并精确对齐。")
    expected = {(int(task), int(init)) for task, ids in config["challenge"]["starts"].items() for init in ids}
    if {(r["task"], r["initial_state"]) for r in manifest["rows"]} != expected:
        raise ValueError("挑战样本不符合已批准10个回合。")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    normalizer = load_baseline(config)
    observer = Observer(normalizer, args.device)
    freeze_reused_models(observer.encoder)
    write_json(args.out / "protocol.json", {
        "model": str(args.model_run / "best.pt"), "model_sha256": file_digest(args.model_run / "best.pt"),
        "best_epoch": training["best_epoch"], "training_already_finished": True,
        "challenge_manifest_sha256": file_digest(evidence_dir / "manifest.json"),
        "source_sha256": file_digest(Path(__file__)), "normalizer": normalizer.state_dict(),
        "thresholds": {"lower": 0.1, "upper": 0.9, "example_only": True, "deployed": False},
        "calibration_fitted": False, "optimizer_created": False, "policy_inference": False,
        "use": "development challenge previously viewed; not independent final test",
    })
    shutil.copy2(Path(__file__), args.out / Path(__file__).name)
    monitor = RunLogger("holding-judge/" + args.out.name, 10, unit="回合", group="独立持物判断器",
                        meta={"output": str(args.out), "model_selection_finished": True, "control_enabled": False})
    episodes, evidence = [], []
    try:
        for number, record in enumerate(manifest["rows"], 1):
            episode, labels = prepare_challenge(record, evidence_dir, observer, args.out)
            episodes.append(episode); evidence.append(labels)
            monitor.log(number, {"encoded_episodes": number})
            print(f"Encoded {number}/10 task={record['task']} init={record['initial_state']}", flush=True)
        dataset = HoldingDataset(episodes, normalizer, args.device)
        logits = predict_logits(model, dataset)
        metrics = score_metrics(logits, dataset, lower=0.1, upper=0.9)
        save_predictions(args.out, dataset, logits, evidence)
        summary = {
            "best_epoch": training["best_epoch"], "metrics": metrics,
            "seconds": time.perf_counter() - started, "contact_replay_all_exact": True,
            "challenge_used_for_model_selection_or_threshold_fit": False, "control_enabled": False,
        }
        write_json(args.out / "summary.json", summary)
        write_json(args.out / "episode-order.json", [episode.metadata for episode in episodes])
        monitor.finish("done", summary={k: v for k, v in summary.items() if k != "metrics"})
        print(json.dumps({k: v for k, v in metrics.items() if k not in
                          ("per_episode", "score_distributions", "calibration_deciles")}), flush=True)
    except BaseException as error:
        write_json(args.out / "error.json", {"error": str(error), "encoded_episodes": len(episodes)})
        monitor.finish("failed", summary={"error": str(error)})
        raise


if __name__ == "__main__":
    main()
