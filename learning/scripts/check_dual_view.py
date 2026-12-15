"""检查双视角的真实示教、相机接线、联合损失与等学习率配方。禁止参数更新或启动仿真。"""

import copy
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

import train_route_one as trainer
from instruction import InstructionFeatures
from joint_optimizer import EqualRateMuon, MuonWithAdamW
from prepare_fresh_stage_one import model_digest
from route_one_flow import sample_joint_flow, supervised_losses, visual_losses
from route_one_holding_runner import RouteOneHoldingRunner

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/dual-view-20261215/preflight.json"
CONFIGS = [ROOT / f"configs/dual-view-{name}-5000-20261215.yaml" for name in ("adamw", "muon")]


def forbid(*args, **kwargs):
    """任何正式训练、优化器更新、训练目录创建尝试都应让检查立即失败。"""
    raise AssertionError("双视角准备期间不得进入训练或更新参数。")


def check_configs():
    """检查两个独立目录、共同训练条件与开训锁，拒绝不同学习率或默认 Muon 形状系数。"""
    configs = [yaml.safe_load(p.read_text()) for p in CONFIGS]
    assert configs[0]["run"]["name"] != configs[1]["run"]["name"]
    stripped = copy.deepcopy(configs)
    for recipe in stripped:
        trainer.validate_fresh_run(recipe)
        assert trainer.training_budget(recipe) == 5000
        try:
            trainer.require_training_confirmation(recipe)
        except ValueError as error:
            assert "等待新的开训指令" in str(error)
        else:
            raise AssertionError("开训锁缺失。")
        del recipe["train"]["optimizer"], recipe["run"]["name"]
    assert stripped[0] == stripped[1]
    for key, value in (("lr", 0.02), ("weight_decay", 0.01), ("adjust_lr_fn", "original")):
        bad = copy.deepcopy(configs[1])
        bad["train"]["optimizer"][key] = value
        try:
            trainer.validate_fresh_run(bad)
        except ValueError:
            continue
        raise AssertionError(f"未拦住 {key} 不一致的配置。")
    return configs


def check_schedule(model, configs):
    """仅计算调度器在 5000 个更新时刻的倍率，检查参数既不漏分也不重复。"""
    ranges = []
    result = {}
    for config in configs:
        settings = config["train"]
        opt, _ = trainer.optimizer_for(model, settings, True)
        scheduler = trainer.learning_rate_schedule(opt, settings)
        flat = [id(p) for group in opt.param_groups for p in group["params"]]
        assert len(flat) == len(set(flat)) == len(list(model.parameters()))
        for group, mult in zip(opt.param_groups, scheduler.lr_lambdas, strict=True):
            assert group["initial_lr"] == 0.0003 and group["weight_decay"] == 0.05
            ranges.append([group["initial_lr"] * mult(k) for k in range(5000)])
        if isinstance(opt, MuonWithAdamW):
            assert isinstance(opt.muon, EqualRateMuon)
            assert opt.muon.param_groups[0]["adjust_lr_fn"] == "identity"
            group = opt.muon.param_groups[0]
            # 用独立矩阵检查本机原生内核和每种长宽比，绝不调用优化器的 step。
            shapes = sorted({tuple(p.shape) for p in group["params"]})
            for shape in shapes:
                g = torch.ones(shape, device="cuda")
                direction, rate = opt.muon.direction(g, g.clone(), group)
                assert rate == group["lr"] and direction.shape == shape and torch.isfinite(direction).all()
            result["unscaled_muon_shapes"] = shapes
            result["muon_group_tensors"] = {k: len(v) for k, v in opt.parameter_names.items()}
            assert result["muon_group_tensors"]["muon"] == 24
        else:
            assert isinstance(opt, torch.optim.AdamW)
            result["adamw_group_tensors"] = len(flat)
    assert len(ranges) == 3 and ranges[0] == ranges[1] == ranges[2]
    return dict(result, equal_lr_steps=len(ranges[0]), first_lr=ranges[0][0],
                last_lr=ranges[0][-1], matrix_lr_multiplier=1.0)


@torch.inference_mode()
def check_camera_paths(model, data):
    """在相同任务、持物分数、目标和噪声下单独改变一路真实视觉，检验三个输出分支的依赖。"""
    model.eval()
    index = int(np.flatnonzero((data.windows[:, 1] >= 0) & (data.chunk_steps == 32))[0])
    x = data.batch([index])
    assert x["history_features"].shape == (1, 8, 32, 128)
    assert x["future_features"].shape == (1, 32, 32, 128)
    assert x["goal_features"].shape == (1, 32, 128)
    assert x["holding_history"].shape == (1, 8, 2)
    assert x["future_actions"].shape == (1, 32, 7)
    seq, start = data.windows[index]
    rows = data.seqs[seq]["rows"]
    torch.testing.assert_close(x["history_features"][0, -1], data.feats[rows[start+7]].float() / data.img_scale)
    torch.testing.assert_close(x["future_features"][0, 0], data.feats[rows[start+8]].float() / data.img_scale)
    torch.testing.assert_close(x["goal_features"][0], data.feats[data.goal_rows[index]].float() / data.img_scale)
    torch.testing.assert_close(x["future_actions"][0, 0], data.actions[rows[start+7]])
    assert not set(x) & {"objects", "contacts", "environment_success"}
    positions = model.spatial_positions(8, 2, x["history_features"].device).reshape(8, 34, 2)
    assert torch.equal(positions[:, :16], positions[:, 16:32])
    assert torch.all(positions[:, 32:] == -1)
    assert not torch.equal(model.camera_embedding.weight[0], model.camera_embedding.weight[1])

    def predictions(batch):
        """固定流时刻、长度和目标，核对图像能直接改变动作速度，不依赖持物判断变化。"""
        h = model.encode_observation_batch(batch)
        assert h.tokens.shape[1] == 8 * 34
        joint = model.predict_joint_velocity(
            h, goal_features=batch["goal_features"], chunk_steps=batch["chunk_steps"],
            future_visual_noisy=torch.zeros_like(batch["future_features"]),
            future_actions_noisy=torch.zeros_like(batch["future_actions"]),
            flow_time=batch["goal_features"].new_zeros(1))
        return model.predict_goal(h), model.predict_steps(h, batch["goal_features"]), joint.actions

    base = predictions(x)
    deltas = {}
    for name, cells in (("fixed", slice(0, 16)), ("wrist", slice(16, 32))):
        changed = x["history_features"].clone()
        changed[:, :, cells] = 0
        test = predictions(dict(x, history_features=changed))
        diffs = [float((a - b).abs().max()) for a, b in zip(base, test)]
        assert all(np.isfinite(diffs)) and min(diffs) > 0
        deltas[name] = dict(zip(("goal", "steps", "actions"), diffs))
    # 右侧补齐步不可污染视觉或动作，也不能变成第二份动作。
    pair = data.batch([int(data.chunk_steps.argmin()), index])
    hist = model.encode_observation_batch(pair)
    out = sample_joint_flow(model, hist, goal_features=pair["goal_features"],
                            chunk_steps=pair["chunk_steps"], iterations=1)
    assert out.visual.shape == (2, 32, 32, 128) and out.actions.shape == (2, 32, 7)
    assert not out.visual[~pair["future_mask"]].any() and not out.actions[~pair["future_mask"]].any()
    return deltas


def check_gradient(model, data, cfg):
    """在真实最长批次上仅求导，检查两路历史到动作的梯度、两路目标和视觉流的等权平均。"""
    model.train()
    size = cfg["train"]["microbatch"]
    ids = np.flatnonzero(data.chunk_steps == 32)[:size]
    assert len(ids) == size == 32
    batch = data.batch(ids, packed=True)
    torch.cuda.reset_peak_memory_stats()
    report = {}
    with torch.autocast("cuda", dtype=torch.float16):
        terms, _ = supervised_losses(model, batch, joint=True, packed=True, view_metrics=report)
        loss = sum(value * cfg["train"]["joint_weights"][key] for key, value in terms.items())
    assert set(terms) == {"goal", "steps", "visual", "actions"}
    for key in ("goal", "visual"):
        torch.testing.assert_close(terms[key], (report[key + "_fixed"] + report[key + "_wrist"]) / 2)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert torch.all(model.camera_embedding.weight.grad.norm(dim=1) > 0)
    peak = torch.cuda.max_memory_allocated() / 2**20
    model.zero_grad(set_to_none=True)
    # 单独对动作损失求输入梯度，此处的目标、长度和持物判断输入都固定。
    model.eval()
    small = data.batch([int(ids[-1])], packed=True)
    image = small["history_features"].detach().requires_grad_(True)
    losses, _ = supervised_losses(model, dict(small, history_features=image), joint=True, packed=True)
    grad, = torch.autograd.grad(losses["actions"], image)
    norms = [float(view.norm()) for view in grad.split(16, dim=2)]
    assert all(np.isfinite(norms)) and min(norms) > 0
    return dict(maximum_batch=size, future_steps=32, finite_gradients=True,
                peak_mib_before_optimizer_state=peak, action_to_input_gradient_norms=norms)

@torch.inference_mode()
def check_online(model, cfg, data, normalizer):
    """用内存里的随机模型和两帧不同的测试图走过在线编码及规划，不连接仿真环境。"""
    checkpoint = {"model": model.state_dict(), "normalizer": normalizer.state_dict(),
                  "snapshot": {"config": cfg, "architecture": "holding_conditioned_joint_transformer"}}
    runner = RouteOneHoldingRunner(checkpoint, data.instruction.tokens.shape[-1], "cuda")
    fixed = np.zeros((256, 256, 3), np.uint8)
    wrist = np.full_like(fixed, 160)
    state = np.array(normalizer.s_mean, dtype=np.float32)
    runner.holding.append(control_step=0, wrist_image=wrist, robot_state=state)
    runner.record_holding_estimate(0)
    images, robot, _ = runner.observe([fixed], [state])
    text = InstructionFeatures(data.instruction.tokens[:1], data.instruction.mask[:1])
    with patch.object(runner.model, "encode_history", wraps=runner.model.encode_history) as encode:
        plan = runner.plan(images, robot, [], text, torch.Generator(device="cuda").manual_seed(7))
        actual = encode.call_args.kwargs["visual"]
        assert actual.shape == (1, 8, 32, 128) and not actual[:, :-1].any()
        torch.testing.assert_close(actual[:, -1, :16], images[:, -1])
        torch.testing.assert_close(actual[:, :, 16:], runner.holding.observation().visual_history)
        assert not torch.equal(actual[:, -1, :16], actual[:, -1, 16:])
    assert plan.goal.shape == (32, 128) and plan.visual.shape == (len(plan.actions), 32, 128)
    assert plan.actions.shape[1] == 7 and np.isfinite(plan.visual).all() and np.isfinite(plan.actions).all()
    return {"camera_order_verified": True, "goal_shape": list(plan.goal.shape),
            "future_visual_per_step": list(plan.visual.shape[1:]), "single_action_width": 7}


def main():
    """阻止优化器更新，核对 53 条示教和两种配方，只在全部通过后写入无更新报告。"""
    torch.set_num_threads(1)
    configs = check_configs()
    cfg = configs[0]
    torch.manual_seed(cfg["train"]["seed"])
    report = {"training_started": False, "optimizer_updates": 0, "simulation_episodes": 0,
              "config_sha256": {p.name: trainer.file_digest(p) for p in CONFIGS}}
    frozen = Path(cfg["holding"]["checkpoint"])
    with ExitStack() as guards:
        for cls in (torch.optim.AdamW, torch.optim.Muon, EqualRateMuon, MuonWithAdamW):
            guards.enter_context(patch.object(cls, "step", forbid))
        guards.enter_context(patch.object(trainer, "run_training", forbid))
        train, val, norm, _ = trainer.load_configured_samplers(cfg, Path(cfg["data"]["subgoals"]), "cuda")
        assert len(train) == 4627 and len(val) == 1188
        assert len(train.seqs) == 43 and len(val.seqs) == 10
        assert train.feats.shape == (5868, 32, 128)
        report["data"] = {"episodes": [len(train.seqs), len(val.seqs)], "windows": [len(train), len(val)],
                          "matched_frames": len(train.feats), "holding": train.holding_snapshot["counts"]}
        target = torch.zeros(1, 2, 32, 128)
        prediction = torch.ones_like(target)
        prediction[:, :, 16:] = 3
        prediction[:, 1] = 100
        combined, parts = visual_losses(prediction, target, torch.tensor([[True, False]]))
        assert parts["fixed"] == 1 and parts["wrist"] == 9 and combined == 5
        model = trainer.build_model(cfg, train, "cuda")
        initial = model_digest(model)
        report["parameters"] = sum(p.numel() for p in model.parameters())
        report["optimizer_plan"] = check_schedule(model, configs)
        report["wiring_only_random_model_max_abs_difference"] = check_camera_paths(model, train)
        report["backward_only"] = check_gradient(model, train, cfg)
        report["in_memory_execution_path"] = check_online(model, cfg, train, norm)
        assert model_digest(model) == initial
        assert trainer.file_digest(frozen) == cfg["holding"]["sha256"]
        report.update(initial_sha256=initial, final_sha256=model_digest(model), result="passed")
    REPORT.parent.mkdir(exist_ok=True, parents=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n")
    print(REPORT.read_text())


if __name__ == "__main__":
    main()
