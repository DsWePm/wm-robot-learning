"""执行用户批准的独立持物小判断器首训，冻结主系统，以逐示教开发BCE选权重并记录明确早停原因。"""

import argparse
import fcntl
import os
import random
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import yaml
from torch.nn import functional as F

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))
from holding_data import HoldingDataset, file_digest, load_baseline, load_demo_episodes, write_json
from holding_judge import HoldingJudge
from holding_metrics import equal_episode_bce, predict_logits, score_metrics
from run_monitor import RunLogger


def assert_approved(config):
    """拒绝误改训练数值或启用控制，确保入口只运行用户已经确认的首训。"""
    expected = {
        "seed": 7, "precision": "float32", "batch_size": 64, "learning_rate": 0.0001,
        "matrix_weight_decay": 0.01, "bias_weight_decay": 0.0, "gradient_clip": 1.0,
        "maximum_epochs": 50, "patience_epochs": 8,
        "sampler": "uniform_episode_then_uniform_eligible_window_with_replacement",
        "selection": "strictly_lower_equal_episode_development_bce", "class_weighting": "none",
    }
    network = {"history": 8, "projection_width": 32, "hidden_width": 64,
               "classifier_width": 32, "dropout": 0.1, "expected_parameters": 120289}
    if config["train"] != expected or config["network"] != network:
        raise ValueError("训练或网络配置偏离已批准首版；新实验须另行确认。")
    if any(config["control"].values()):
        raise ValueError("首训不得接管控制、启动RL或主模型微调。")


def save_checkpoint(path, model, optimizer, epoch, best_epoch, best_bce, stale_epochs, config, snapshot, rng):
    """原子保存独立网络、优化器、停止计数和随机状态；不保存或改写主模型。"""
    temporary = path.with_suffix(".tmp")
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
        "best_epoch": best_epoch, "best_bce": best_bce, "stale_epochs": stale_epochs,
        "config": config, "snapshot": snapshot, "numpy_rng": rng.bit_generator.state,
        "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all(),
        "python_rng": random.getstate(),
    }, temporary)
    temporary.replace(path)


def train(config, config_path, output, device):
    """最多50轮；每轮抽N个明确窗口并验证，8轮严格未改善则停止，不自动续训。"""
    assert_approved(config)
    output.mkdir(parents=True, exist_ok=False)
    lock = (LAB / "outputs/holding-judge/training.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    seed = config["train"]["seed"]
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = np.random.default_rng(seed)
    normalizer = load_baseline(config)
    episodes = load_demo_episodes(config)
    datasets = {split: HoldingDataset(value, normalizer, device) for split, value in episodes.items()}
    network = {key: config["network"][key] for key in
               ("projection_width", "hidden_width", "classifier_width", "dropout")}
    model = HoldingJudge(**network).to(device)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != config["network"]["expected_parameters"]:
        raise ValueError("网络参数量与已确认方案不同。")
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.parameters() if p.ndim > 1], "weight_decay": 0.01},
        {"params": [p for p in model.parameters() if p.ndim <= 1], "weight_decay": 0.0},
    ], lr=config["train"]["learning_rate"])
    inputs = [config_path, Path(config["data"]["labels"]) / "manifest.json",
              Path(config["data"]["manifest"]), Path(config["data"]["features"]) / "wm_store.npz",
              Path(config["data"]["features"]) / "wm_store_index.csv"]
    sources = [Path(__file__)] + [LEARNING / "src" / name for name in (
        "holding_data.py", "holding_judge.py", "holding_observation.py", "holding_labels.py", "holding_metrics.py")]
    snapshot = {
        "input_sha256": {str(path): file_digest(path) for path in inputs},
        "source_sha256": {str(path): file_digest(path) for path in sources},
        "baseline_sha256": config["baseline"]["sha256"], "normalizer": normalizer.state_dict(),
        "challenge_used_for_training_or_selection": False,
    }
    for path in sources:
        shutil.copy2(path, output / path.name)
    shutil.copy2(config_path, output / "config.yaml")
    write_json(output / "protocol.json", {
        "authorization": "2026-11-26用户同意完整首版方案后开训，仅独立判断器。",
        "config": config, "snapshot": snapshot, "parameters": parameters,
        "training_episodes": len(episodes["train"]), "development_episodes": len(episodes["val"]),
        "loss": "equal-episode binary cross entropy over labels >=0; unknown frames excluded",
        "stop": "8 epochs without strictly lower development equal-episode BCE, or epoch 50",
        "frozen": ["ResNet", "PCA", "9000 joint model"], "main_models_instantiated": False,
        "recovery_actions_trained": False, "reward": None, "device": device,
    })
    monitor = RunLogger("holding-judge/" + output.name, 50, unit="轮", group="独立持物判断器",
                        meta={"output": str(output), "parameters": parameters,
                              "main_model_frozen": True, "patience_epochs": 8})
    best_bce, best_epoch, stale, history, updates = float("inf"), 0, 0, [], 0
    started = time.perf_counter()
    try:
        for epoch in range(1, 51):
            epoch_started = time.perf_counter()
            model.train()
            sampled = datasets["train"].draw_epoch(rng)
            total_loss = 0.0
            for start in range(0, len(sampled), 64):
                ids = sampled[start:start + 64]
                observation = datasets["train"].observation(ids)
                targets = torch.as_tensor(datasets["train"].labels[ids], dtype=torch.float32, device=device)
                logits = model(observation)
                loss = F.binary_cross_entropy_with_logits(logits, targets)
                if not torch.isfinite(loss):
                    raise FloatingPointError("分类损失非有限，保存错误并停止，不能自动改配方重训。")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                total_loss += float(loss.detach()) * len(ids)
                updates += 1
            train_logits = predict_logits(model, datasets["train"])
            val_logits = predict_logits(model, datasets["val"])
            train_bce = equal_episode_bce(train_logits, datasets["train"])
            val_bce = equal_episode_bce(val_logits, datasets["val"])
            improved = val_bce < best_bce
            if improved:
                best_bce, best_epoch, stale = val_bce, epoch, 0
            else:
                stale += 1
            row = {"epoch": epoch, "updates": updates, "sampled_windows": len(sampled),
                   "sampled_train_bce": total_loss / len(sampled), "train_bce": train_bce,
                   "val_bce": val_bce, "new_best": improved, "stale_epochs": stale,
                   "seconds": time.perf_counter() - epoch_started}
            history.append(row)
            save_checkpoint(output / "latest.pt", model, optimizer, epoch, best_epoch, best_bce, stale, config, snapshot, rng)
            if improved:
                shutil.copy2(output / "latest.pt", output / "best.pt")
            write_json(output / "history.json", history)
            monitor.log(epoch, {"train/bce": train_bce, "val/bce": val_bce,
                                "sampled_train/bce": row["sampled_train_bce"],
                                "lr": config["train"]["learning_rate"]},
                        note="开发损失刷新最低" if improved else f"开发损失连续{stale}轮未刷新")
            print(__import__("json").dumps(row), flush=True)
            if stale >= 8:
                break
        last_epoch = history[-1]["epoch"]
        reason = "development_bce_no_improvement_8_epochs" if stale >= 8 else "maximum_50_epochs"
        best = torch.load(output / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(best["model"])
        report = {}
        for split, dataset in datasets.items():
            logits = predict_logits(model, dataset)
            np.savez_compressed(output / f"{split}-predictions.npz", logits=logits, labels=dataset.labels,
                                sequence_ids=dataset.sequence_ids, frame=dataset.frames)
            report[split] = score_metrics(logits, dataset, lower=0.1, upper=0.9)
        summary = {
            "best_epoch": best_epoch, "last_epoch": last_epoch, "updates": updates,
            "best_development_bce": best_bce, "stop_reason": reason,
            "seconds": time.perf_counter() - started, "parameters": parameters,
            "main_model_sha256_after": file_digest(config["baseline"]["checkpoint"]),
            "metrics": report, "challenge_used_for_selection": False,
            "deployed_thresholds": None, "control_enabled": False,
        }
        if summary["main_model_sha256_after"] != config["baseline"]["sha256"]:
            raise ValueError("冻结主模型文件发生变化，不能宣布结果有效。")
        write_json(output / "summary.json", summary)
        monitor.finish("early_stopped" if stale >= 8 else "done",
                       summary={k: v for k, v in summary.items() if k != "metrics"})
        print(__import__("json").dumps({k: v for k, v in summary.items() if k != "metrics"}), flush=True)
    except BaseException as error:
        write_json(output / "error.json", {"error": str(error), "last_completed_epoch": len(history)})
        monitor.finish("failed", summary={"error": str(error), "last_completed_epoch": len(history)})
        raise
    finally:
        lock.close()


def main():
    """仅接受正式配置、独立输出目录与设备，禁止暗中覆盖权重或接管控制器。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    train(config, args.config, args.out, args.device)


if __name__ == "__main__":
    main()
