"""准备新架构第一阶段正常示教训练，核对随机初始化与真实批次；不执行优化器更新。"""

import argparse
import copy
import hashlib
import importlib
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
ROOT = LEARNING.parent
sys.path.insert(0, str(LEARNING / "src"))
from joint_optimizer import MuonWithAdamW
from route_one_flow import supervised_losses
from train_route_one import (
    build_model, file_digest, load_configured_samplers, optimizer_for,
    require_training_confirmation, validate_fresh_run,
)


def model_digest(model):
    """计算随机主模型的参数摘要，证明预检前后没有发生权重更新。"""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def forbidden_update(*args, **kwargs):
    """任何误入训练参数更新或主模型旧状态加载的调用均立即中止。"""
    raise AssertionError("第一阶段当前仅准备，不得更新参数或载入旧主模型状态。")


def check_guardrails(config):
    """确认待审配方不能开训，且第一阶段拒绝旧权重和恢复数据混入。"""
    try:
        require_training_confirmation(config)
    except ValueError as error:
        pending = str(error)
    else:
        raise AssertionError("本轮配方尚未确认，不应允许训练。")
    rejected = []
    for label in ("old_weights", "recovery_data"):
        changed = copy.deepcopy(config)
        if label == "old_weights":
            changed["run"]["initial_checkpoint"] = "/forbidden/old-model.pt"
        else:
            changed["data"]["include_recovery"] = True
        try:
            validate_fresh_run(changed)
        except ValueError:
            rejected.append(label)
        else:
            raise AssertionError(f"无效第一阶段设置没有被拒绝：{label}")
    return {"pending_training_rejected": pending, "invalid_inputs_rejected": rejected}


def prepare(config_path, report_path, device):
    """加载43／10正常示教、创建随机主模型、检查最大候选批次反向和Muon数学核。"""
    config = yaml.safe_load(config_path.read_text())
    report = {"date": "2026-12-11", "training_started": False, "optimizer_updates": 0,
              "proposal_sha256": file_digest(config_path), "configuration_status": config["approval"]["status"],
              "stage": config["run"]["stage"], "initialization": "random", "old_main_checkpoints_read": []}
    report["guardrails"] = check_guardrails(config)
    torch.manual_seed(config["train"]["seed"])
    torch.set_num_threads(1)
    frozen = Path(config["holding"]["checkpoint"]).resolve()
    frozen_before = file_digest(frozen)
    reads = []
    original_load = torch.load

    def checked_load(path, *args, **kwargs):
        """仅允许读取仍冻结使用的判断器及预训练编码资产，拒绝归档或活动旧主模型。"""
        if isinstance(path, (str, Path)):
            candidate = Path(path).resolve()
            if candidate.is_relative_to(ROOT / "wm-robot-lab/outputs") and candidate != frozen:
                raise AssertionError(f"准备第一阶段时试图读取旧主模型：{candidate}")
            if candidate.is_relative_to(ROOT.parent / "Job-archive"):
                raise AssertionError("从零训练准备不应依赖归档权重。")
            reads.append(str(candidate))
        return original_load(path, *args, **kwargs)

    with patch.object(torch, "load", checked_load), \
         patch.object(torch.optim.Muon, "step", forbidden_update), \
         patch.object(torch.optim.AdamW, "step", forbidden_update):
        train, development, normalizer, metadata = load_configured_samplers(
            config, Path(config["data"]["subgoals"]), device,
        )
        train_keys = {(int(row["meta"]["task"]), int(row["meta"]["episode"])) for row in train.seqs}
        validation_keys = {(int(row["meta"]["task"]), int(row["meta"]["episode"])) for row in development.seqs}
        assert not train_keys & validation_keys
        assert len(train) == 4627 and len(development) == 1188
        assert len(train.seqs) == 43 and len(development.seqs) == 10
        assert train.holding_snapshot["new_action_labels"] == 0
        report["data"] = {"train_episodes": len(train.seqs), "development_episodes": len(development.seqs),
                          "train_windows": len(train), "development_windows": len(development),
                          "recovery_windows": 0, "train_keys": sorted(train_keys),
                          "development_keys": sorted(validation_keys),
                          "normalizer": normalizer.state_dict(),
                          "holding": train.holding_snapshot,
                          "manifest_sha256": file_digest(config["data"]["replays"]),
                          "subgoals_sha256": file_digest(config["data"]["subgoals"])}
        with patch("joint_transformer.GoalConditionedJointTransformer.load_state_dict", forbidden_update):
            model = build_model(config, train, device)
        before = model_digest(model)
        assert model.spatial_encoding == "rope2d" and model.cell_position is None
        assert not model.holding_projection.weight.detach().any()
        optimizer, scaler = optimizer_for(model, config["train"], device == "cuda" and config["train"]["amp"])
        assert isinstance(optimizer, MuonWithAdamW)
        ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
        assert len(ids) == len(set(ids)) == len(list(model.parameters()))
        batch_size = config["train"]["microbatch"]
        selected = np.full(batch_size, int(np.argmax(train.chunk_steps)), dtype=np.int64)
        batch = train.batch(selected, packed=True)
        assert int(batch["chunk_steps"].max()) == 32
        assert set(batch) >= {"holding_history", "history_features", "history_states", "history_actions",
                             "history_mask", "instruction_tokens", "instruction_mask"}
        assert not any(key in batch for key in ("objects", "contacts", "environment_success"))
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        scales = []
        started = time.perf_counter()
        for attempt in range(8):
            optimizer.zero_grad(set_to_none=True)
            scale = scaler.get_scale()
            scales.append(scale)
            with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
                losses, _ = supervised_losses(model, batch, joint=True, packed=True)
                total = sum(config["train"]["joint_weights"][name] * term for name, term in losses.items())
            scaler.scale(total).backward()
            scaler.unscale_(optimizer)
            gradients_finite = all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
            if gradients_finite:
                break
            scaler.update(new_scale=scale / 2)
        else:
            raise FloatingPointError("候选最大批次在8次梯度缩放检查后仍有非有限梯度。")
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config["train"]["grad_clip"])
        assert torch.isfinite(norm)
        kernel = importlib.import_module("torch.optim._muon")
        for parameter in optimizer.muon.param_groups[0]["params"]:
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            result = kernel._zeropower_via_newtonschulz(
                parameter.grad, config["train"]["optimizer"]["ns_coefficients"],
                config["train"]["optimizer"]["ns_steps"], config["train"]["optimizer"]["eps"],
            )
            assert result.shape == parameter.shape and torch.isfinite(result).all()
        if device == "cuda":
            torch.cuda.synchronize()
        assert model_digest(model) == before
        state_bytes = sum(p.numel() * p.element_size() for p in optimizer.muon.param_groups[0]["params"])
        state_bytes += 2 * sum(p.numel() * p.element_size() for p in optimizer.adamw.param_groups[0]["params"])
        report["preflight"] = {
            "microbatch": batch_size, "future_steps": 32, "history_frames": 8,
            "holding_input_shape": list(batch["holding_history"].shape),
            "finite_gradients": True, "initial_gradient_scales_checked": scales,
            "joint_loss_from_random_initialization_not_a_score": {name: float(term.detach()) for name, term in losses.items()},
            "forward_backward_and_pure_kernel_seconds": time.perf_counter() - started,
            "peak_allocated_mib_without_optimizer_state": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
            "estimated_optimizer_state_mib_not_allocated": state_bytes / 2**20,
            "muon_tensors": len(optimizer.parameter_names["muon"]),
            "adamw_tensors": len(optimizer.parameter_names["adamw"]),
            "model_parameters": sum(p.numel() for p in model.parameters()),
            "model_initial_sha256": before, "model_after_sha256": model_digest(model),
            "native_optimizer_step_called": False,
        }
        # 验证未来执行器能读取新架构检查点，不启动环境，也不执行任何控制动作。
        from route_one_holding_runner import RouteOneHoldingRunner
        candidate_checkpoint = {
            "model": model.state_dict(), "normalizer": normalizer.state_dict(), "step": 0,
            "snapshot": {"config": config, "architecture": "holding_conditioned_joint_transformer",
                         "holding": train.holding_snapshot},
        }
        runner = RouteOneHoldingRunner(candidate_checkpoint, train.instruction.tokens.shape[-1], device, over_32="cap")
        assert runner.model.spatial_encoding == "rope2d"
        assert runner.norm.state_dict() == normalizer.state_dict()
        report["execution_interface_without_simulation"] = {
            "new_checkpoint_loaded": True, "old_main_checkpoint_required": False,
            "camera_probe_scale_from_small_asset": True,
        }
        assert model_digest(model) == before
        report["weight_reads"] = reads
        report["frozen_holding_unchanged"] = file_digest(frozen) == frozen_before
        assert report["frozen_holding_unchanged"]
        report["result"] = "passed"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"result": report["result"], "data": {key: report["data"][key] for key in
                     ("train_episodes","development_episodes","train_windows","development_windows","recovery_windows")},
                     "preflight": report["preflight"], "training_started": False, "optimizer_updates": 0},
                    ensure_ascii=False, indent=2), flush=True)


def main():
    """仅执行待审配方的无更新输入准备，输出报告而不创建正式训练运行。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=LEARNING / "configs/stage-one-fresh-20261211.proposal.yaml")
    parser.add_argument("--report", type=Path, default=LEARNING / "reports/fresh-restart-20261211/preflight.json")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    prepare(args.config, args.report, args.device)


if __name__ == "__main__":
    main()
