"""检查 CUDA、ACT 小规模优化、动作推理与本地权重保存加载，确认训练工具链可用。"""

from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy


def main() -> None:
    """组织本文件执行流程：检查 CUDA、ACT 小规模优化、动作推理与本地权重保存加载，确认训练工具链可用。"""
    assert torch.cuda.is_available(), "CUDA is unavailable in this WSL environment"
    torch.manual_seed(7)
    torch.set_num_threads(4)
    torch.cuda.reset_peak_memory_stats()
    output = Path(__file__).resolve().parents[1] / "outputs" / "smoke"
    output.mkdir(parents=True, exist_ok=True)

    tensor = torch.randn(128, 128, device="cuda", requires_grad=True)
    with torch.autocast("cuda", dtype=torch.float16):
        cuda_loss = (tensor @ tensor.T).square().mean()
    cuda_loss.backward()
    assert torch.isfinite(tensor.grad).all(), "Non-finite CUDA FP16 gradients"

    config = ACTConfig(
        device="cuda",
        input_features={
            "observation.images.agentview": PolicyFeature(FeatureType.VISUAL, (3, 128, 128)),
            "observation.state": PolicyFeature(FeatureType.STATE, (8,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        chunk_size=5,
        n_action_steps=1,
        dim_model=128,
        n_heads=4,
        dim_feedforward=512,
        n_encoder_layers=1,
        n_decoder_layers=1,
        n_vae_encoder_layers=1,
        pretrained_backbone_weights=None,
    )
    policy = ACTPolicy(config).to("cuda")
    optimizer = torch.optim.AdamW(policy.get_optim_params(), lr=1e-4)
    batch = {
        "observation.images.agentview": torch.rand(1, 3, 128, 128, device="cuda"),
        "observation.state": torch.randn(1, 8, device="cuda"),
        "action": torch.randn(1, 5, 7, device="cuda"),
        "action_is_pad": torch.zeros(1, 5, dtype=torch.bool, device="cuda"),
    }
    losses = []
    policy.train()
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        loss, _ = policy(batch)
        assert torch.isfinite(loss), "Non-finite ACT loss"
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in policy.parameters() if p.grad is not None)
        optimizer.step()
        losses.append(loss.item())

    observations = {key: value for key, value in batch.items() if key.startswith("observation.")}
    action = policy.select_action(observations)
    assert action.shape == (1, 7) and torch.isfinite(action).all()
    checkpoint = output / "act_synthetic_checkpoint"
    policy.save_pretrained(checkpoint)
    reloaded = ACTPolicy.from_pretrained(checkpoint).to("cuda")
    reloaded_action = reloaded.select_action(observations)
    torch.testing.assert_close(action, reloaded_action)
    torch.cuda.synchronize()

    report = {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in ("torch", "torchvision", "lerobot", "hf-libero", "torchcodec")},
        "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0),
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "native_bf16": torch.cuda.is_bf16_supported(including_emulation=False),
        "fp16_backward": True,
        "act_optimizer_steps": len(losses),
        "act_losses": losses,
        "action_shape": list(action.shape),
        "checkpoint_reload_matches": True,
        "peak_allocated_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "scope": "Synthetic installation smoke test; not demonstration training or a policy success-rate result.",
    }
    (output / "training_check.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
