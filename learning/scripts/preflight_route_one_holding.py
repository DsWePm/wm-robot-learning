"""对已确认的持物接入微调做一次最大长度批次的显存／反向检查，不执行优化器更新或改写模型。"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))

from finetune_route_one_holding import load_connected_data, require_approval
from holding_conditioned_transformer import HoldingConditionedJointTransformer
from holding_data import file_digest, write_json
from route_one_flow import supervised_losses


def check(config_path, report):
    """使用真实训练窗口中最长的32个样本检查显存、损失和新增投影梯度，保持所有权重文件不变。"""
    config = yaml.safe_load(config_path.read_text())
    require_approval(config)
    if not torch.cuda.is_available():
        raise RuntimeError("已确认的CUDA训练设备不可用。")
    torch.set_num_threads(1)
    torch.manual_seed(config["train"]["seed"])
    baseline, train, development, norm, metadata, inputs = load_connected_data(config, "cuda")
    model = HoldingConditionedJointTransformer(
        **config["model"], text_width=train.instruction.tokens.shape[-1]).cuda().train()
    model.load_baseline_state(baseline["model"])
    torch.cuda.reset_peak_memory_stats()
    size = config["train"]["microbatch"]
    indices = np.argsort(-train.chunk_steps, kind="stable")[:size]
    batch = train.batch(indices, packed=True)
    with torch.autocast("cuda", dtype=torch.float16, enabled=config["train"]["amp"]):
        losses, _ = supervised_losses(model, batch, joint=True, packed=True)
        total = sum(config["train"]["joint_weights"][name] * loss for name, loss in losses.items())
    if not torch.isfinite(total):
        raise FloatingPointError("检查批次损失非有限。")
    total.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config["train"]["grad_clip"],
                                              error_if_nonfinite=True)
    torch.cuda.synchronize()
    result = {
        "passed": True, "optimizer_updates": 0, "device": torch.cuda.get_device_name(),
        "microbatch": size, "future_slots": batch["future_actions"].shape[1],
        "train_windows": len(train), "development_windows": len(development),
        "losses": {name: float(value.detach()) for name, value in losses.items()},
        "gradient_norm_before_clip": float(gradient),
        "holding_projection_gradient_present": model.holding_projection.weight.grad is not None,
        "holding_projection_weight_still_zero": not bool(model.holding_projection.weight.any()),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "normalizer_unchanged": norm.state_dict() == baseline["normalizer"],
        "baseline_sha256": file_digest(config["baseline"]["checkpoint"]),
        "holding_sha256": file_digest(config["holding"]["checkpoint"]),
        "shutdown_enabled": config["completion"]["shutdown_windows_after_success"],
        "approved_config_sha256": file_digest(config_path),
        "source_sha256": file_digest(Path(__file__)),
    }
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report, result)
    print(__import__("json").dumps(result, ensure_ascii=False, indent=2))


def main():
    """读取正式配置，完成一次检查并退出，不启动正式训练或关机。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    check(args.config, args.report)


if __name__ == "__main__":
    main()
