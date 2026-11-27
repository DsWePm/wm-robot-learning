"""核对补抓数据接入、掩码、因果持物输入与真实最大批次反向；不执行优化器更新或启动仿真。"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LEARNING / "src"))
from finetune_route_one_holding import load_connected_data, require_approval
from holding_conditioned_transformer import HoldingConditionedJointTransformer
from holding_data import file_digest, write_json
from holding_runtime import HoldingThresholds, WristHoldingRuntime
from recovery_joint_data import check_supervised_windows
from route_one_flow import supervised_losses
from run_grasp_policy_pilot import Observer


def reject_bad_masks():
    """用最小反例确认旧错误动作不能冒充监督，同时检查老师尾段遗漏会被拦住。"""
    fixture = SimpleNamespace(seqs=[{}], windows=np.asarray([[0, -7], [0, -6]]),
                              H=8, remaining_steps=np.asarray([2, 1]))
    check_supervised_windows(fixture, [np.asarray([True, True])])
    rejected = 0
    for masks in ([np.asarray([False, True])], [np.asarray([True, True, True])]):
        try:
            check_supervised_windows(fixture, masks)
        except ValueError:
            rejected += 1
    assert rejected == 2
    return rejected


def compare_mixed_batches(train):
    """逐项比较混合批次与各原采样器，涵盖重复乱序索引及不同未来长度的补零。"""
    normal, recovery = train.samplers
    boundary = len(normal)
    indices = np.asarray([boundary, 0, boundary + len(recovery) - 1,
                          len(normal) - 1, boundary, 7])
    mixed = train.batch(indices, packed=True)
    for position, index in enumerate(indices):
        sampler, local = (normal, index) if index < boundary else (recovery, index - boundary)
        original = sampler.batch(np.asarray([local]), packed=True)
        for name, value in original.items():
            if name in ("future_features", "future_actions", "future_mask"):
                width = value.shape[1]
                torch.testing.assert_close(mixed[name][position:position + 1, :width], value, rtol=0, atol=0)
                assert not mixed[name][position, width:].any()
            else:
                torch.testing.assert_close(mixed[name][position:position + 1], value, rtol=0, atol=0)
    return len(indices)


def compare_runtime_scores(config, normalizer, recovery, device):
    """以在线连续真实历史复算首、八帧、接管和末帧分数，排查批量编码的时间泄漏与对齐错误。"""
    directory = Path(config["data"]["recovery_prepared"])
    import csv
    with (directory / "manifest.csv").open(encoding="utf-8") as stream:
        record = next(csv.DictReader(stream))
    source = Path(record["data_directory"]) / "observations.npz"
    with np.load(source, allow_pickle=False) as saved:
        images, states, actions = saved["wrist_images"], saved["states"], saved["actions"]
    runtime = WristHoldingRuntime(config["holding"]["checkpoint"], Observer(normalizer, device),
                                  thresholds=HoldingThresholds(config["holding"]["lower"], config["holding"]["upper"]))
    selected = {0, 7, int(record["context_actions"]), len(states) - 1}
    discrepancies = []
    offset = int(record["row"])
    for step in range(len(states)):
        runtime.append(control_step=step, wrist_image=images[step], robot_state=states[step],
                       previous_action=actions[step - 1] if step else None)
        if step in selected:
            result = runtime.estimate()
            cached = float(recovery.observations[offset + step, 0])
            discrepancies.append(abs(result.probability - cached))
            np.testing.assert_allclose(result.probability, cached, rtol=1e-4, atol=1e-5)
    return {"frames_compared": sorted(selected), "maximum_absolute_probability_difference": max(discrepancies)}


def check(config_path, report, device):
    """准备配置可读但不可开训；检查真实输入、完整标签和无参数更新的反向计算。"""
    config = yaml.safe_load(config_path.read_text())
    try:
        require_approval(config)
    except ValueError as error:
        approval_error = str(error)
    else:
        raise AssertionError("本轮尚未确认的候选配置竟能开训。")
    # 即使将审批字段置为确认，缺少已锁定的恢复评估现场仍须拦截。
    import copy
    approved = copy.deepcopy(config)
    approved["approval"]["status"] = "confirmed_by_user"
    for key in ("data", "holding_condition", "recovery_data", "recovery_sampling", "recovery_evaluation", "training_recipe"):
        approved["approval"][key] = True
    try:
        require_approval(approved)
    except ValueError as error:
        qualification_error = str(error)
        assert "现场尚未" in qualification_error
    else:
        raise AssertionError("缺少恢复评估清单时不应开训。")
    rejected_masks = reject_bad_masks()
    torch.set_num_threads(1)
    torch.manual_seed(config["train"]["seed"])
    baseline, train, development, norm, metadata, snapshot = load_connected_data(config, device)
    normal, recovery = train.samplers
    assert (len(normal.seqs), len(recovery.seqs), len(development.seqs)) == (43, 22, 10)
    assert (len(normal), len(recovery), len(train), len(development)) == (4627, 3734, 8361, 1188)
    mixed_count = compare_mixed_batches(train)
    runtime = compare_runtime_scores(config, norm, recovery, device)
    # 每段首个老师动作必须看到接管前实际历史，而不能把旧错误动作当未来标签。
    boundary_checks = 0
    for sequence, meta in enumerate(recovery.seqs):
        start = int(meta["meta"]["context_actions"])
        choices = np.flatnonzero((recovery.windows[:, 0] == sequence) &
                                 (recovery.windows[:, 1] + recovery.H - 1 == start))
        assert len(choices) == 1
        batch = recovery.batch(choices, packed=True)
        row = int(meta["rows"][start])
        torch.testing.assert_close(batch["future_actions"][0, 0], recovery.actions[row], rtol=0, atol=0)
        next_row = int(meta["rows"][start + 1])
        torch.testing.assert_close(batch["future_features"][0, 0],
                                   recovery.feats[next_row].float() / recovery.img_scale, rtol=0, atol=0)
        boundary_checks += 1
    model = HoldingConditionedJointTransformer(**config["model"],
                    text_width=train.instruction.tokens.shape[-1]).to(device).train()
    model.load_baseline_state(baseline["model"])
    before = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    # 最长16个正常窗口加16个补抓窗口，验证实际32×32上界而非只测短样本。
    indices = np.r_[np.argsort(-normal.chunk_steps, kind="stable")[:16],
                    len(normal) + np.argsort(-recovery.chunk_steps, kind="stable")[:16]]
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    batch = train.batch(indices, packed=True)
    amp = device == "cuda" and config["train"]["amp"]
    with torch.autocast(device, dtype=torch.float16, enabled=amp):
        losses, _ = supervised_losses(model, batch, joint=True, packed=True)
        total = sum(config["train"]["joint_weights"][name] * value for name, value in losses.items())
    assert torch.isfinite(total)
    total.backward()
    gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), config["train"]["grad_clip"],
                                              error_if_nonfinite=True)
    assert model.holding_projection.weight.grad is not None
    assert not model.holding_projection.weight.any()
    for name, value in model.state_dict().items():
        assert torch.equal(before[name], value.detach().cpu()), name
    assert file_digest(config["baseline"]["checkpoint"]) == config["baseline"]["sha256"]
    assert file_digest(config["holding"]["checkpoint"]) == config["holding"]["sha256"]
    result = {"passed": True, "approval_guard_blocked": approval_error,
              "qualification_guard_blocked": qualification_error, "invalid_masks_rejected": rejected_masks, "mixed_batch_rows_checked": mixed_count,
              "teacher_boundary_transitions_checked": boundary_checks, "online_holding_comparison": runtime,
              "normal_train_windows": len(normal), "recovery_train_windows": len(recovery),
              "combined_train_windows": len(train), "ordinary_development_windows": len(development),
              "normal_window_content_bitexact": True, "normalizer_unchanged": norm.state_dict() == baseline["normalizer"],
              "optimizer_updates": 0, "model_parameters_unchanged_after_backward": True,
              "future_slots": batch["future_mask"].shape[1], "batch_size": len(indices),
              "losses": {key: float(value.detach()) for key, value in losses.items()},
              "gradient_norm_before_clip": float(gradient),
              "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else None,
              "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else None,
              "training_started": False, "shutdown_requested": False,
              "config_sha256": file_digest(config_path), "source_sha256": file_digest(Path(__file__))}
    report.parent.mkdir(parents=True, exist_ok=True)
    write_json(report, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main():
    """把检查结果保存为报告，明确没有权重更新、正式训练或关机行为。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    check(args.config, args.report, args.device)


if __name__ == "__main__":
    main()
