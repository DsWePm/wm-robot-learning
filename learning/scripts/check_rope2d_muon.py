"""在不执行原生优化器更新的前提下核验2D RoPE、Muon分组、AMP协调与旧9000模型兼容。"""

import argparse
import copy
import hashlib
import importlib
import io
import json
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
ROOT = LEARNING.parent
sys.path.insert(0, str(LEARNING / "src"))
from artifact_paths import historical_weight
from holding_conditioned_transformer import HoldingConditionedJointTransformer
from instruction import InstructionFeatures
from joint_optimizer import MuonWithAdamW, build_joint_optimizer, validate_optimizer_settings
from joint_transformer import GoalConditionedJointTransformer
from rotary_spatial import SpatialRoPEDecoderLayer, rotate_spatial_2d
from route_one_flow import supervised_losses


def file_hash(path):
    """读取已有文件的SHA-256，不保存或改写任何模型权重。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_hash(model):
    """为内存模型参数和缓冲计算摘要，确认前后向与接口检查没有修改权重。"""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def synthetic_batch(device, slots, batch_size=2):
    """生成仅供接口测试的合成历史、文本与未来标签；不读取训练／验证／测试轨迹。"""
    lengths = torch.tensor([1] + [slots] * (batch_size - 1), device=device)
    history_mask = torch.ones(batch_size, 8, dtype=torch.bool, device=device)
    history_mask[0, :2] = False
    text_mask = torch.ones(batch_size, 5, dtype=torch.bool, device=device)
    text_mask[0, -2:] = False
    return {
        "history_features": torch.randn(batch_size, 8, 16, 128, device=device),
        "history_states": torch.randn(batch_size, 8, 8, device=device),
        "history_actions": torch.randn(batch_size, 7, 7, device=device),
        "history_mask": history_mask,
        "instruction_tokens": torch.randn(batch_size, 5, 384, device=device),
        "instruction_mask": text_mask,
        "goal_features": torch.randn(batch_size, 16, 128, device=device),
        "chunk_steps": lengths,
        "remaining_steps": lengths,
        "step_targets": lengths - 1,
        "future_features": torch.randn(batch_size, slots, 16, 128, device=device),
        "future_actions": torch.randn(batch_size, slots, 7, device=device),
        "future_mask": torch.arange(slots, device=device)[None] < lengths[:, None],
    }


def check_rotation_math(theta, device):
    """验证空间相对位移、不改变范数、横纵轴独立及非视觉令牌恒等变换。"""
    query = torch.randn(2, 4, 16, 64, device=device)
    key = torch.randn_like(query)
    cells = torch.arange(16, device=device)
    positions = torch.stack((cells % 4, cells // 4), dim=-1)
    rotated = rotate_spatial_2d(query, positions, theta)
    torch.testing.assert_close(rotated.norm(dim=-1), query.norm(dim=-1), rtol=1e-6, atol=2e-6)
    logits = rotated @ rotate_spatial_2d(key, positions, theta).transpose(-1, -2)
    shift = positions + positions.new_tensor([3, 2])
    shifted = rotate_spatial_2d(query, shift, theta) @ rotate_spatial_2d(key, shift, theta).transpose(-1, -2)
    torch.testing.assert_close(logits, shifted, rtol=1e-4, atol=2e-5)
    neutral = torch.full_like(positions, -1)
    torch.testing.assert_close(rotate_spatial_2d(query, neutral, theta), query, rtol=0, atol=0)
    horizontal = rotate_spatial_2d(query, positions + positions.new_tensor([1, 0]), theta)
    vertical = rotate_spatial_2d(query, positions + positions.new_tensor([0, 1]), theta)
    torch.testing.assert_close(horizontal[..., 32:], rotated[..., 32:], rtol=0, atol=0)
    torch.testing.assert_close(vertical[..., :32], rotated[..., :32], rtol=0, atol=0)
    assert not torch.equal(horizontal[..., :32], rotated[..., :32])
    assert not torch.equal(vertical[..., 32:], rotated[..., 32:])
    return {"theta": theta, "relative_position_and_norm": True, "axes_independent": True, "nonvisual_identity": True}


def check_attention_masks(theta, device):
    """以零旋转对照原生注意力，验证QKV布局、布尔／浮点掩码及文本掩码方向。"""
    settings = dict(d_model=16, nhead=4, dim_feedforward=64, dropout=0.0,
                    activation="gelu", batch_first=True, norm_first=True)
    ordinary = torch.nn.TransformerDecoderLayer(**settings).to(device).eval()
    rotary = SpatialRoPEDecoderLayer(**settings, rope_theta=theta).to(device).eval()
    rotary.load_state_dict(ordinary.state_dict(), strict=True)
    sequence = torch.randn(2, 7, 16, device=device)
    text = torch.randn(2, 4, 16, device=device)
    padding = torch.zeros(2, 7, dtype=torch.bool, device=device)
    padding[0, -2:] = True
    text_padding = torch.zeros(2, 4, dtype=torch.bool, device=device)
    text_padding[0, -1] = True
    blocked = torch.triu(torch.ones(7, 7, dtype=torch.bool, device=device), diagonal=1)
    positions = torch.full((7, 2), -1, dtype=torch.long, device=device)
    with torch.no_grad():
        expected = ordinary(sequence, text, tgt_mask=blocked, tgt_key_padding_mask=padding,
                            memory_key_padding_mask=text_padding)
        actual = rotary(sequence, text, spatial_positions=positions, tgt_mask=blocked,
                        tgt_key_padding_mask=padding, memory_key_padding_mask=text_padding)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        additive = torch.zeros(7, 7, device=device).masked_fill(blocked, -torch.inf)
        floating = rotary(sequence, text, spatial_positions=positions, tgt_mask=additive,
                          tgt_key_padding_mask=padding, memory_key_padding_mask=text_padding)
        torch.testing.assert_close(floating, actual, rtol=0, atol=0)
    return {"zero_rotation_matches_pytorch": True, "padding_and_attention_mask": True}


def check_model_paths(config, theta, device, *, amp, slots):
    """运行全部输出路径与反向，检查三处空间布局、变长补齐及主模型权重前后相同。"""
    settings = {**config["model"], "rope_theta": theta}
    model = GoalConditionedJointTransformer(**settings, text_width=384).to(device).train()
    before = model_hash(model)
    assert model.cell_position is None
    assert not any("cell_position" in name for name, _ in model.named_parameters())
    captured = []

    def capture_positions(module, args, kwargs):
        """只记录首层接收的坐标以检查历史、目标和未来格子均进入真实注意力。"""
        captured.append(kwargs["spatial_positions"].detach().cpu().clone())

    handle = model.transformer.blocks.layers[0].register_forward_pre_hook(capture_positions, with_kwargs=True)
    batch = synthetic_batch(device, slots)
    with torch.autocast(device, dtype=torch.float16, enabled=amp):
        losses, _ = supervised_losses(model, batch, joint=True)
        loss = sum(config["train"]["joint_weights"][name] * term for name, term in losses.items())
    assert torch.isfinite(loss)
    loss.backward()
    assert all(parameter.grad is None or torch.isfinite(parameter.grad).all()
               for parameter in model.parameters())
    for name in ["goal_head.weight", "step_head.weight", "visual_velocity.weight", "action_velocity.weight"]:
        gradient = dict(model.named_parameters())[name].grad
        assert gradient is not None and gradient.abs().sum() > 0, name
    handle.remove()
    assert [len(position) for position in captured] == [144, 161, 162 + slots * 17]
    assert torch.equal(captured[0], model.spatial_positions(8, 2, "cpu"))
    assert torch.equal(captured[1][-17:], model.spatial_positions(1, 1, "cpu"))
    assert torch.equal(captured[2][144:162], model.spatial_positions(1, 2, "cpu"))
    assert torch.equal(captured[2][162:], model.spatial_positions(slots, 1, "cpu"))
    model.eval()
    with torch.no_grad():
        history = model.encode_observation_batch(batch)
        goal = model.predict_goal(history)
        values = dict(goal_features=goal, chunk_steps=batch["chunk_steps"],
                      future_visual_noisy=torch.randn_like(batch["future_features"]),
                      future_actions_noisy=torch.randn_like(batch["future_actions"]),
                      flow_time=torch.full((2,), 0.5, device=device))
        output = model.predict_joint_velocity(history, **values)
        assert not output.visual[0, 1:].any() and not output.actions[0, 1:].any()
        poisoned = {**batch, "history_features": batch["history_features"].clone(),
                    "history_states": batch["history_states"].clone(), "history_actions": batch["history_actions"].clone()}
        poisoned["history_features"][0, :2] = 100
        poisoned["history_states"][0, :2] = 100
        poisoned["history_actions"][0, :2] = 100
        other = model.encode_observation_batch(poisoned)
        torch.testing.assert_close(model.predict_goal(other), goal, rtol=1e-5, atol=1e-5)
    assert model_hash(model) == before
    model.zero_grad(set_to_none=True)
    result = {"device": device, "amp": amp, "theta": theta, "future_slots": slots,
              "all_heads_have_finite_gradients": True, "spatial_token_counts": [144, 161, 162 + slots * 17],
              "padded_history_is_not_read": True, "weights_unchanged": True}
    del model, batch, loss, losses
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def check_holding_path(config, theta):
    """确认持物接入也使用同一空间布局，零投影与原路线一等价且判断器输入梯度仍被截断。"""
    settings = {**config["model"], "rope_theta": theta, "text_width": 384}
    ordinary = GoalConditionedJointTransformer(**settings).eval()
    connected = HoldingConditionedJointTransformer(**settings).eval()
    connected.load_baseline_state(ordinary.state_dict())
    batch = synthetic_batch("cpu", 2)
    holding = torch.stack((torch.rand(2, 8), torch.randint(0, 2, (2, 8)).float()), dim=-1).requires_grad_()
    with torch.no_grad():
        first = ordinary.encode_observation_batch(batch)
        second = connected.encode_observation_batch({**batch, "holding_history": holding})
        torch.testing.assert_close(first.tokens, second.tokens, rtol=0, atol=0)
        assert torch.equal(first.spatial_positions, second.spatial_positions)
    connected.predict_goal(connected.encode_observation_batch({**batch, "holding_history": holding})).square().mean().backward()
    assert holding.grad is None
    return {"holding_path_uses_rope": True, "zero_projection_equivalent": True, "judge_input_detached": True}


def check_legacy_checkpoint():
    """按旧快照严格加载9000权重，并与改动前Git源码逐值比较历史、目标、步数和联合流。"""
    path = historical_weight(ROOT / "wm-robot-lab/outputs/route-one/release-withdraw-seed7-20261125/best.pt")
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    previous = subprocess.check_output(["git", "-C", str(ROOT), "show", "d2a0b40:learning/src/joint_transformer.py"], text=True)
    module = types.ModuleType("read_only_legacy_joint_transformer")
    sys.modules[module.__name__] = module
    exec(compile(previous, "<git:d2a0b40:joint_transformer>", "exec"), module.__dict__)
    settings = {**checkpoint["snapshot"]["config"]["model"], "text_width": 384}
    old = module.GoalConditionedJointTransformer(**settings).eval()
    current = GoalConditionedJointTransformer(**settings).eval()
    old.load_state_dict(checkpoint["model"], strict=True)
    current.load_state_dict(checkpoint["model"], strict=True)
    batch = synthetic_batch("cpu", 2)
    with torch.no_grad():
        first, second = old.encode_observation_batch(batch), current.encode_observation_batch(batch)
        torch.testing.assert_close(first.tokens, second.tokens, rtol=0, atol=0)
        goal = old.predict_goal(first)
        torch.testing.assert_close(goal, current.predict_goal(second), rtol=0, atol=0)
        torch.testing.assert_close(old.predict_steps(first, goal), current.predict_steps(second, goal), rtol=0, atol=0)
        arguments = dict(goal_features=goal, chunk_steps=batch["chunk_steps"],
                         future_visual_noisy=batch["future_features"], future_actions_noisy=batch["future_actions"],
                         flow_time=torch.full((2,), 0.5))
        a, b = old.predict_joint_velocity(first, **arguments), current.predict_joint_velocity(second, **arguments)
        torch.testing.assert_close(a.visual, b.visual, rtol=0, atol=0)
        torch.testing.assert_close(a.actions, b.actions, rtol=0, atol=0)
    return {"strict_9000_load": True, "legacy_outputs_bitwise_equal": True}


def check_optimizer(config, theta, device):
    """核对分组、真实工厂、调度、状态恢复和AMP整批跳过；原生step均被禁止或模拟。"""
    sys.path.insert(0, str(LEARNING / "scripts"))
    from train_route_one import learning_rate_schedule, optimizer_for
    model = GoalConditionedJointTransformer(**{**config["model"], "rope_theta": theta}, text_width=384).to(device)
    before = model_hash(model)
    settings = copy.deepcopy(config["train"])
    settings["optimizer"]["lr"] = 0.0  # 仅构造验证，绝不作为正式学习率或调用原生step。
    optimizer, _ = optimizer_for(model, settings, amp=False)
    assert isinstance(optimizer, MuonWithAdamW)
    assert isinstance(optimizer.muon, torch.optim.Muon) and isinstance(optimizer.adamw, torch.optim.AdamW)
    trainable = {id(value) for value in model.parameters() if value.requires_grad}
    collected = [id(value) for group in optimizer.param_groups for value in group["params"]]
    assert set(collected) == trainable and len(collected) == len(trainable)
    assert all(value.ndim == 2 for value in optimizer.muon.param_groups[0]["params"])
    assert all(name.startswith("transformer.blocks.layers.") for name in optimizer.parameter_names["muon"])
    assert "goal_head.weight" in optimizer.parameter_names["adamw"]
    assert "history_position.weight" in optimizer.parameter_names["adamw"]
    schedule = learning_rate_schedule(optimizer, settings)
    assert optimizer.param_groups[0] is optimizer.muon.param_groups[0]
    assert optimizer.param_groups[1] is optimizer.adamw.param_groups[0]
    assert schedule.get_last_lr() == [group["lr"] for group in optimizer.param_groups]
    muon_parameter = optimizer.muon.param_groups[0]["params"][0]
    adam_parameter = optimizer.adamw.param_groups[0]["params"][0]
    optimizer.muon.state[muon_parameter]["momentum_buffer"] = torch.ones_like(muon_parameter)
    optimizer.adamw.state[adam_parameter] = {
        "step": torch.tensor(7.0), "exp_avg": torch.ones_like(adam_parameter),
        "exp_avg_sq": torch.full_like(adam_parameter, 2.0),
    }
    stream = io.BytesIO()
    torch.save(optimizer.state_dict(), stream)
    stream.seek(0)
    restored = build_joint_optimizer(model, settings)
    restored.load_state_dict(torch.load(stream, map_location=device, weights_only=False))
    torch.testing.assert_close(restored.muon.state[muon_parameter]["momentum_buffer"], torch.ones_like(muon_parameter))
    assert restored.param_groups[0] is restored.muon.param_groups[0]
    assert restored.param_groups[1] is restored.adamw.param_groups[0]
    try:
        restored.load_state_dict({"state": {}, "param_groups": []})
    except ValueError:
        pass
    else:
        raise AssertionError("旧AdamW状态不得装入Muon。")
    amp_checks = []
    if device == "cuda":
        for bad_group in (None, "muon", "adamw"):
            restored.zero_grad(set_to_none=True)
            scaler = torch.amp.GradScaler("cuda")
            scalar_loss = muon_parameter.square().mean() + adam_parameter.square().mean()
            scaler.scale(scalar_loss).backward()
            if bad_group is not None:
                parameter = muon_parameter if bad_group == "muon" else adam_parameter
                parameter.grad.flatten()[0] = torch.inf
            with patch.object(restored.muon, "step", return_value=None) as first, \
                 patch.object(restored.adamw, "step", return_value=None) as second:
                scaler.unscale_(restored)
                scaler.step(restored)
                scaler.update()
                expected = 1 if bad_group is None else 0
                assert first.call_count == second.call_count == expected
            amp_checks.append({"infinite_gradient_group": bad_group, "both_dispatched": bad_group is None})
    assert model_hash(model) == before
    result = {"muon_tensors": len(optimizer.parameter_names["muon"]),
              "adamw_tensors": len(optimizer.parameter_names["adamw"]),
              "muon_parameters": sum(p.numel() for p in optimizer.muon.param_groups[0]["params"]),
              "adamw_parameters": sum(p.numel() for p in optimizer.adamw.param_groups[0]["params"]),
              "every_trainable_parameter_covered_once": True, "scheduler_shares_native_groups": True,
              "state_roundtrip_without_updates": True, "amp_coordination_with_mocked_steps": amp_checks,
              "verification_muon_lr_only": 0.0, "weights_unchanged": True,
              "installed_muon_settings_excluding_verification_lr": {
                  name: value for name, value in optimizer.muon.defaults.items() if name != "lr"
              }}
    names = optimizer.parameter_names
    del model, optimizer, restored
    if device == "cuda":
        torch.cuda.empty_cache()
    return result, names


def check_muon_kernel(device):
    """仅调用Muon内部正交化数学核检查本机dtype支持，不向任何参数施加更新。"""
    implementation = importlib.import_module("torch.optim._muon")
    outputs = []
    for shape in [(256, 256), (768, 256), (1024, 256), (256, 1024)]:
        gradient = torch.randn(shape, device=device)
        actual = implementation._zeropower_via_newtonschulz(gradient, (3.4445, -4.775, 2.0315), 5, 1e-7)
        assert actual.shape == gradient.shape and torch.isfinite(actual).all()
        outputs.append({"shape": shape, "dtype": str(actual.dtype), "finite": True})
    return outputs


def forbid_native_step(*args, **kwargs):
    """一旦验证误入原生参数更新就立刻报错，防止把结构检查变成训练。"""
    raise AssertionError("当前任务禁止执行原生优化器step。")


def main():
    """执行无训练验证并保存报告；全部现有基线与判断器文件前后摘要必须一致。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--report", type=Path, default=LEARNING / "reports/rope2d-muon-20261210/checks.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = yaml.safe_load((LEARNING / "configs/route-one.yaml").read_text())
    protected = [
        historical_weight(ROOT / "wm-robot-lab/outputs/route-one/release-withdraw-seed7-20261125/best.pt"),
        ROOT / "wm-robot-lab/outputs/holding-judge/wrist-seed7-20261126/best.pt",
    ]
    before = {str(path): file_hash(path) for path in protected}
    report = {"torch_version": torch.__version__, "device": args.device, "native_optimizer_updates": 0,
              "training_started": False, "test_inputs": "synthetic_only", "candidate_thetas_tested_not_selected": [100.0, 10000.0]}
    report.update({
        "configured_spatial_encoding": config["model"]["spatial_encoding"],
        "configured_rope_theta": config["model"].get("rope_theta"),
        "configured_training_muon_lr": config["train"]["optimizer"].get("lr"),
        "configuration_pending": [name for name, value in (
            ("model.rope_theta", config["model"].get("rope_theta")),
            ("train.optimizer.lr", config["train"]["optimizer"].get("lr")),
        ) if value is None],
    })
    if args.device == "cuda":
        report["gpu"] = torch.cuda.get_device_name()
        report["compute_capability"] = torch.cuda.get_device_capability()
    with patch.object(torch.optim.Muon, "step", forbid_native_step), \
         patch.object(torch.optim.AdamW, "step", forbid_native_step):
        try:
            validate_optimizer_settings(config["train"])
        except ValueError as error:
            if config["train"]["optimizer"].get("lr") is not None:
                raise
            report["pending_training_is_blocked"] = str(error)
        else:
            report["pending_training_is_blocked"] = False
        report["rotation_math"] = [check_rotation_math(theta, args.device) for theta in (100.0, 10000.0)]
        report["attention_masks"] = check_attention_masks(100.0, args.device)
        report["model_paths"] = [check_model_paths(config, theta, "cpu", amp=False, slots=2)
                                 for theta in (100.0, 10000.0)]
        if args.device == "cuda":
            report["model_paths"].append(check_model_paths(config, 100.0, "cuda", amp=True, slots=32))
        report["holding_path"] = check_holding_path(config, 100.0)
        report["legacy"] = check_legacy_checkpoint()
        report["optimizer"], names = check_optimizer(config, 100.0, args.device)
        report["muon_pure_kernel"] = check_muon_kernel(args.device)
    after = {str(path): file_hash(path) for path in protected}
    assert before == after
    report["protected_weights_unchanged"] = after
    report["result"] = "passed"
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    (args.report.parent / "optimizer-parameter-groups.json").write_text(
        json.dumps(names, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
