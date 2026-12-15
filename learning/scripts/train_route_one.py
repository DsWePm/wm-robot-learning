"""训练当前路线一的目标头、步数头及视觉动作联合流匹配，并保存验证指标与续训状态。"""

import argparse
import fcntl
import hashlib
import math
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent / "wm-robot-lab"
sys.path.insert(0, str(LEARNING / "src"))

from joint_data import JointSubgoalSampler, MANIFEST, dual_view_store, replay_sequences
from holding_conditioned_transformer import HoldingConditionedJointTransformer
from holding_joint_data import connect_holding_predictions
from joint_transformer import GoalConditionedJointTransformer
from joint_optimizer import build_joint_optimizer, validate_optimizer_settings
from route_one_flow import supervised_losses
from route_one_subgoals import MAX_CHUNK_STEPS
from run_monitor import PAUSE_EXIT, RunLogger, pause_requested
from wm_data import load_store, make_normalizer


def load_samplers(subgoals, device, *, wrist_features=None):
    """仅加载白名单内训练与验证示教到设备，使用训练统计量构建目标条件采样器。"""
    store, index = load_store()
    train_sequences = replay_sequences(index, "train")
    val_sequences = replay_sequences(index, "val")
    train_metadata = [sequence["meta"] for sequence in train_sequences]
    normalizer = make_normalizer(store, train_metadata)

    # 显存中只缓存白名单内已批准的示教。
    sequences = train_sequences + val_sequences
    ids = np.concatenate([sequence["rows"] for sequence in sequences])
    recorded = {name: store[name][ids] for name in ("feats", "states", "actions")}
    offset = 0
    for sequence in sequences:
        length = len(sequence["rows"])
        sequence["rows"] = np.arange(offset, offset + length)
        offset += length

    if wrist_features is not None:
        recorded = dual_view_store(recorded, sequences, normalizer, wrist_features)
    train = JointSubgoalSampler(recorded, train_sequences, normalizer, subgoals=subgoals, device=device)
    val = JointSubgoalSampler(recorded, val_sequences, normalizer, subgoals=subgoals, device=device)
    return train, val, normalizer, train_metadata


DIAGNOSTIC_STAGE = "normal_supervised_optimizer_diagnostic"
DUAL_STAGE = "dual_view_optimizer_control"
FRESH_STAGES = ("normal_supervised", DIAGNOSTIC_STAGE, DUAL_STAGE)


def validate_dual_recipe(config):
    """核实双相机顺序、预算与两种优化器的可比条件，不授予训练许可。"""
    settings = config["train"]
    control = config["control"]
    opt = settings["optimizer"]
    if (not config["model"].get("dual_view") or not config["holding"]["enabled"]
            or not config["data"].get("wrist_features")
            or control["camera_order"] != ["agentview", "robot0_eye_in_hand"]
            or control["per_view_loss"] != "mean"
            or config["model"]["spatial_encoding"] != "rope2d" or config["model"]["rope_theta"] != 100):
        raise ValueError("双视角对照需要同一对相机、2D RoPE、持物条件和等权视觉损失。")
    if (settings["max_steps"] != control["learning_rate_schedule_horizon"] or settings["max_steps"] != 30000
            or control["actual_update_budget"] != 5000 or control["snapshot_steps"] != [4000, 5000]
            or settings["goal_only_steps"] != 2000 or settings["early_stopping"]
            or settings["eval_every"] != 500 or settings["lr_warmup"] != 500):
        raise ValueError("实际 5000 步和学习率曲线的 30000 步不可互换，必须按确认的里程碑保存。")
    if (settings["seed"] != 7 or settings["effective_batch"] != 32 or settings["microbatch"] != 32
            or settings["validation_batch"] != 16 or settings["grad_clip"] != 1
            or not settings["amp"] or not settings["group_by_length"]
            or settings["joint_weights"] != {"goal": 0.5, "steps": 0.5, "visual": 1.0, "actions": 1.0}):
        raise ValueError("双视角对照要求同一批量、随机种子、精度和损失权重。")
    if (settings["lr"] != 0.0003 or settings["weight_decay"] != 0.05
            or opt["name"] not in {"adamw", "muon"}
            or (opt["name"] == "muon" and (opt.get("adjust_lr_fn") != "identity"
                or opt.get("lr") != settings["lr"] or opt.get("weight_decay") != settings["weight_decay"]))):
        raise ValueError("本次必须同学习率和衰减，Muon 禁用按矩阵形状调整。")


def training_budget(config):
    """将实际更新上限与学习率曲线分开，原长训与检查点暂停规则保持兼容。"""
    if config.get("run", {}).get("stage") == DUAL_STAGE:
        return config["control"]["actual_update_budget"]
    return config["train"]["max_steps"]


def validate_fresh_run(config):
    """校验第一阶段只从随机主模型开始、只用正常示教；不检查用户确认，以便先准备输入。"""
    run = config.get("run", {})
    if config.get("model", {}).get("dual_view") and run.get("stage") != DUAL_STAGE:
        raise ValueError("双视角必须使用单独对照配置和开训确认。")
    if run.get("stage") not in FRESH_STAGES:
        return
    if run.get("initialization") != "random" or run.get("initial_checkpoint") is not None:
        raise ValueError("第一阶段必须随机初始化主模型，不得接续旧权重。")
    if config.get("baseline") or config["data"].get("include_recovery") is not False:
        raise ValueError("本阶段不加载旧主模型，也不混入恢复示教。")
    if run["stage"] == DUAL_STAGE:
        validate_dual_recipe(config)
        return
    expected_optimizer = "adamw" if run["stage"] == DIAGNOSTIC_STAGE else "muon"
    if (config["model"].get("spatial_encoding") != "rope2d"
            or config["train"]["optimizer"].get("name") != expected_optimizer):
        raise ValueError(f"本次从零训练要求使用2D RoPE和{expected_optimizer}。")


def require_training_confirmation(config):
    """在任何数据加载或显存试更新之前校验本轮完整配方确认，历史配置维持原入口约定。"""
    validate_fresh_run(config)
    approval = config.get("approval")
    if config.get("run", {}).get("stage") == DUAL_STAGE:
        if not approval or approval.get("dual_view_start") is not True:
            raise ValueError("双视角配方已确认，用户要求等待新的开训指令。")
    if config.get("run", {}).get("stage") == DIAGNOSTIC_STAGE:
        if not approval or approval.get("optimizer_diagnostic") is not True:
            raise ValueError("全 AdamW 对照需要单独确认。")
    if approval is not None and (
        approval.get("status") != "confirmed_by_user" or approval.get("stage_one_recipe") is not True
    ):
        raise ValueError("第一阶段配方尚待用户确认；当前只能准备输入和进行无更新检查。")


def load_configured_samplers(config, subgoals, device):
    """仅按正常白名单加载43／10示教，可附加冻结判断器预测；不读取任何旧主模型权重。"""
    validate_fresh_run(config)
    expected = config.get("data", {})
    wrist = expected["wrist_features"] if config["model"].get("dual_view") else None
    train, development, normalizer, metadata = load_samplers(subgoals, device, wrist_features=wrist)
    if config.get("run", {}).get("stage") in FRESH_STAGES:
        if Path(expected["replays"]).resolve() != MANIFEST.resolve() or Path(expected["subgoals"]).resolve() != Path(subgoals).resolve():
            raise ValueError("第一阶段必须使用已列明的正常示教清单和完整目标标签。")
    actual = {"expected_train_episodes": len(train.seqs),
              "expected_development_episodes": len(development.seqs),
              "expected_train_windows": len(train),
              "expected_development_windows": len(development)}
    for name, count in actual.items():
        if name in expected and expected[name] != count:
            raise ValueError(f"正常示教数量与候选配方不同：{name}，实际{count}")
    holding = config.get("holding", {})
    if holding.get("enabled", False):
        if holding.get("frozen") is not True or file_digest(Path(holding["checkpoint"])) != holding["sha256"]:
            raise ValueError("持物输入只接受已核对的冻结腕部判断器。")
        train, development, snapshot = connect_holding_predictions(
            train, development, normalizer=normalizer, holding_checkpoint=holding["checkpoint"],
            lower=holding["lower"], upper=holding["upper"],
        )
        train.holding_snapshot = snapshot
        development.holding_snapshot = snapshot
    return train, development, normalizer, metadata


def build_model(config, sampler, device):
    """随机建立主干与输出头；可选零初始化持物输入，不加载旧模型或旧优化器状态。"""
    holding = config.get("holding", {}).get("enabled", False)
    if holding and not hasattr(sampler, "holding_snapshot"):
        raise ValueError("启用持物输入时，采样器必须已接入冻结判断器的真实历史。")
    model_class = HoldingConditionedJointTransformer if holding else GoalConditionedJointTransformer
    return model_class(**config["model"], text_width=sampler.instruction.tokens.shape[-1]).to(device)


def optimizer_for(model, settings, amp):
    """按配置建立 Muon＋辅助 AdamW 或历史 AdamW，并创建统一半精度梯度缩放器。"""
    optimizer = build_joint_optimizer(model, settings)
    return optimizer, torch.amp.GradScaler("cuda", enabled=amp)


def learning_rate_schedule(optimizer, settings):
    """创建预热与余弦衰减的学习率调度器，不改变配置中的训练总步数。"""
    def multiplier(step):
        """计算当前优化步对应的预热比例和余弦衰减倍率。"""
        warmup = min(1.0, (step + 1) / settings["lr_warmup"])
        phase = min(1.0, step / settings["max_steps"])
        return warmup * (0.1 + 0.45 * (1.0 + math.cos(math.pi * phase)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, multiplier)


def sample_scales(sampler, positions, total_examples, total_steps):
    """分别计算样本数权重与有效未来步数权重，保证微批累积的损失口径一致。"""
    valid_steps = int(sampler.chunk_steps[positions].sum())
    return len(positions) / total_examples, valid_steps / total_steps


def train_update(
    model, sampler, indices, microbatch, settings, optimizer, scaler, joint, *, group_by_length=False,
):
    """对一次已抽取的训练批次进行微批累积、梯度裁剪和优化更新，返回更新是否实际生效及分项指标。"""
    optimizer.zero_grad(set_to_none=True)
    packed = joint and group_by_length
    if packed and microbatch < len(indices):
        # 只重排本次更新已经抽到的样本，保持原来的采样分布。
        indices = indices[np.argsort(sampler.chunk_steps[indices], kind="stable")]
    total_steps = int(sampler.chunk_steps[indices].sum())
    metrics = {}
    for start in range(0, len(indices), microbatch):
        positions = indices[start:start + microbatch]
        example_scale, flow_scale = sample_scales(sampler, positions, len(indices), total_steps)
        batch = sampler.batch(positions, packed=packed)
        with torch.autocast("cuda", dtype=torch.float16, enabled=scaler.is_enabled()):
            view_metrics = {}
            losses, _ = supervised_losses(model, batch, joint=joint, packed=packed, view_metrics=view_metrics)
            weights = settings["joint_weights"] if joint else {"goal": 1.0, "steps": 1.0}
            scaled = {
                name: term * (flow_scale if name in {"visual", "actions"} else example_scale)
                for name, term in losses.items()
            }
            total = sum(weights[name] * term for name, term in scaled.items())
        # 相机分项仅作诊断，绝不能作为额外损失再加到 total 上。
        for name, term in view_metrics.items():
            scaled[name] = term * (flow_scale if name.startswith("visual_") else example_scale)
        scaler.scale(total).backward()
        for name, term in scaled.items():
            metrics[name] = metrics.get(name, 0) + term.detach()

    scaler.unscale_(optimizer)
    gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings["grad_clip"])
    if not scaler.is_enabled() and not torch.isfinite(gradient_norm):
        raise FloatingPointError("Non-finite training gradient.")
    old_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    applied = scaler.get_scale() >= old_scale
    return applied, metrics


@torch.no_grad()
def evaluate(model, sampler, microbatch, joint, *, seed, amp):
    """用固定验证随机流遍历验证窗口，按样本或有效步加权汇总损失与步数命中率。"""
    model.eval()
    generator = torch.Generator(device=sampler.dev).manual_seed(seed)
    total_steps = int(np.minimum(sampler.remaining_steps, MAX_CHUNK_STEPS).sum())
    values = {}
    counts = torch.zeros(4, device=sampler.dev, dtype=torch.int64)
    for start in range(0, len(sampler), microbatch):
        positions = np.arange(start, min(start + microbatch, len(sampler)))
        example_scale, flow_scale = sample_scales(sampler, positions, len(sampler), total_steps)
        batch = sampler.batch(positions)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            view_metrics = {}
            losses, step_counts = supervised_losses(
                model, batch, joint=joint, generator=generator, measure_steps=True, view_metrics=view_metrics,
            )
        for name, term in {**losses, **view_metrics}.items():
            scale = flow_scale if name.startswith("visual") or name == "actions" else example_scale
            values[name] = values.get(name, 0) + term * scale
        counts += step_counts

    model.train()
    metrics = {name: float(term) for name, term in values.items()}
    within, finite, overflow_correct, overflow = counts.tolist()
    if finite:
        metrics["steps_within_2"] = within / finite
    if overflow:
        metrics["over_32_accuracy"] = overflow_correct / overflow
    if not all(math.isfinite(value) for value in metrics.values()):
        raise FloatingPointError("Non-finite validation metric.")
    return metrics


def probe_memory(config, sampler, device, microbatch):
    """用临时模型执行一次更新以检查显存占用，包括优化器缓冲；不会修改正式训练权重。"""
    settings = config["train"]
    model = build_model(config, sampler, device)
    optimizer, scaler = optimizer_for(model, settings, device == "cuda" and settings["amp"])
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    longest = int(np.argmax(sampler.remaining_steps))
    indices = np.full(microbatch, longest, dtype=np.int64)
    # 临时执行一次更新，以包含优化器缓冲的真实显存开销。
    for _ in range(8):
        applied, metrics = train_update(model, sampler, indices, microbatch, settings, optimizer, scaler, joint=True)
        if applied:
            break
    else:
        raise FloatingPointError("No finite update during the training memory check.")
    memory = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0
    print(f"Checked microbatch {microbatch}, longest chunk {min(MAX_CHUNK_STEPS, sampler.remaining_steps[longest])}; "
          f"peak allocated {memory:.0f} MiB; losses { {name: round(float(term), 5) for name, term in metrics.items()} }",
          flush=True)


def check_microbatch(config, sampler, device, microbatch):
    """按现有允许列表尝试微批大小，返回通过显存检查的设置。"""
    candidates = [size for size in (32, 16, 4, 2, 1) if size <= microbatch]
    for size in candidates:
        try:
            probe_memory(config, sampler, device, size)
        except torch.cuda.OutOfMemoryError:
            print(f"Microbatch {size} exceeded available GPU memory.", flush=True)
        else:
            return size
        if device == "cuda":
            torch.cuda.empty_cache()
    raise RuntimeError("GPU memory check failed for all approved microbatch sizes.")


def save_atomic(path, state):
    """先保存临时权重文件再替换目标，失败时清理临时文件。"""
    draft = path.with_suffix(".tmp")
    try:
        torch.save(state, draft)
        draft.replace(path)
    finally:
        draft.unlink(missing_ok=True)


def file_digest(path):
    """计算文件的 SHA-256 摘要，跟踪标签和白名单版本。"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_training(args, config, train, val, normalizer, train_metadata, run_dir):
    """执行目标／步数预热及联合训练，记录验证、早停和续训状态。"""
    require_training_confirmation(config)
    settings = config["train"]
    snapshot = {
        "config": config,
        "labels_sha256": file_digest(args.subgoals),
        "replay_manifest_sha256": file_digest(MANIFEST),
        "training_tasks": sorted({meta["task"] for meta in train_metadata}),
    }
    if config.get("run", {}).get("stage") in FRESH_STAGES:
        snapshot["initialization"] = "random"
        snapshot["initial_checkpoint"] = None
        snapshot["recovery_actions_in_training"] = 0
    if hasattr(train, "holding_snapshot"):
        snapshot["holding"] = train.holding_snapshot
        snapshot["architecture"] = "holding_conditioned_joint_transformer"
    dual = config.get("run", {}).get("stage") == DUAL_STAGE
    budget = training_budget(config)
    milestones = config["control"]["snapshot_steps"] if dual else ()
    if dual:
        folder = Path(config["data"]["wrist_features"])
        snapshot["dual_view"] = {
            "camera_order": config["control"]["camera_order"],
            "wrist_sha256": {key: file_digest(folder / key)
                             for key in ("wm_store.npz", "wm_store_index.csv", "protocol.json")},
        }
    early_stopping = settings.get("early_stopping", True)
    latest = run_dir / "latest.pt"
    if latest.exists() != args.resume:
        raise SystemExit("Use --resume with an existing run checkpoint, or a fresh run name for a new run.")

    model = build_model(config, train, args.device)
    if dual:
        initial_hash = hashlib.sha256()
        for name, value in model.state_dict().items():
            initial_hash.update(name.encode())
            initial_hash.update(value.detach().cpu().contiguous().numpy().tobytes())
        snapshot["dual_view"]["initial_model_sha256"] = initial_hash.hexdigest()
    optimizer, scaler = optimizer_for(model, settings, args.device == "cuda" and settings["amp"])
    schedule = learning_rate_schedule(optimizer, settings)
    rng = np.random.default_rng(settings["seed"])
    step, bad, best_step, best, elapsed = 0, 0, 0, float("inf"), 0.0
    if args.resume:
        state = torch.load(latest, map_location="cpu", weights_only=False)
        if state["snapshot"] != snapshot:
            raise ValueError("Resume requires the same configuration and replay labels.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        rng.bit_generator.state = state["sample_rng"]
        torch.set_rng_state(state["torch_rng"])
        if args.device == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"])
        step, bad, best_step, best, elapsed = (state[key] for key in ("step", "bad", "best_step", "best", "elapsed"))
        del state

    if dual and step >= budget:
        raise SystemExit("双视角训练已达到本轮上限，不允许在原目录追加训练。")
    if args.inspect_at and step >= args.inspect_at:
        raise SystemExit("The requested inspection update has already been reached.")

    run_id = f"route-one/{args.run_name}"
    started = time.perf_counter() - elapsed
    stop_requested = False

    def stop_handler(*_):
        """收到终止信号时只设置停训标记，让主循环在安全位置保存状态。"""
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop_handler)
    signal.signal(signal.SIGINT, stop_handler)
    metadata = {
        "training_tasks": snapshot["training_tasks"],
        "seed": settings["seed"],
        "train_windows": len(train),
        "val_windows": len(val),
        "microbatch": args.microbatch,
        "effective_batch": settings["effective_batch"],
        "group_by_length": args.group_by_length,
        "validation_batch": args.validation_batch,
        "inspect_at_update": args.inspect_at or None,
        "supervision": "goal_and_steps_then_joint_flow",
        "goal_only_steps": settings["goal_only_steps"],
        "labels_sha256": snapshot["labels_sha256"],
        "weights": settings["joint_weights"],
        "output": str(run_dir),
    }
    # 对照在检查点结束，学习率仍按完整日程计算，监视器只显示本次批准的更新数。
    total = (config["diagnosis"]["actual_update_budget"]
             if config.get("run", {}).get("stage") == DIAGNOSTIC_STAGE else budget)
    if dual:
        metadata["camera_order"] = config["control"]["camera_order"]
        metadata["optimizer"] = settings["optimizer"]["name"]
    monitor = RunLogger(run_id, total, unit="次参数更新", group="路线一",
                        meta=metadata, resume=args.resume, current=step, elapsed=elapsed)
    monitor.update_meta(early_stopping_enabled=early_stopping,
                        initialization=config.get("run", {}).get("initialization", "historical_configuration"))

    def checkpoint(keep_best=False, inspection_metrics=None):
        """保存模型、优化器、随机流和调度状态；按现有联合验证规则可另存最佳权重。"""
        state = {
            "snapshot": snapshot, "model": model.state_dict(), "normalizer": normalizer.state_dict(),
            "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(), "scaler": scaler.state_dict(),
            "sample_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state() if args.device == "cuda" else None,
            "step": step, "bad": bad, "best_step": best_step, "best": best,
            "elapsed": time.perf_counter() - started,
        }
        save_atomic(latest, state)
        if keep_best:
            save_atomic(run_dir / "best.pt", {
                "model": state["model"], "normalizer": state["normalizer"], "snapshot": snapshot,
                "step": step, "joint_validation": best,
            })
        if inspection_metrics is not None:
            save_atomic(run_dir / f"inspection_{step}.pt", {
                "model": state["model"], "normalizer": state["normalizer"], "snapshot": snapshot,
                "step": step, "validation": inspection_metrics,
            })

    print(f"{run_id}: {len(train)} training examples, {len(val)} validation examples; microbatch={args.microbatch}.",
          flush=True)
    sums, interval_count, skipped = {}, 0, 0
    interval_started, interval_start_step = time.perf_counter(), step
    try:
        while step < budget and (not early_stopping or bad < settings["patience"]):
            joint = step >= settings["goal_only_steps"]
            if dual:
                # AMP 遇到溢出时重试同一个窗口和噪声，防止两组从此错开一批样本。
                sample_state = rng.bit_generator.state
                noise_state = torch.cuda.get_rng_state() if args.device == "cuda" else torch.get_rng_state()
                used_lr = optimizer.param_groups[0]["lr"]
                if any(group["lr"] != used_lr or group["weight_decay"] != settings["weight_decay"]
                       for group in optimizer.param_groups):
                    raise ValueError("主干和辅助优化器超参数不同步。")
            indices = rng.integers(0, len(train), settings["effective_batch"])
            applied, metrics = train_update(
                model, train, indices, args.microbatch, settings, optimizer, scaler, joint,
                group_by_length=args.group_by_length,
            )
            if applied:
                step += 1
                schedule.step()
                skipped = 0
                for key, value in metrics.items():
                    sums[key] = sums.get(key, 0) + value
                interval_count += 1
                monitor.progress(step)
                if step == 1:
                    checkpoint()
                    print(f"First optimizer update saved; phase={'joint flow' if joint else 'goal and steps'}.", flush=True)
                if joint and step == settings["goal_only_steps"] + 1:
                    monitor.update_meta(phase="joint_flow")
                inspect_now = step == args.inspect_at
                if step % settings["eval_every"] == 0 or step == budget or inspect_now:
                    val_metrics = evaluate(model, val, args.validation_batch, joint, seed=settings["seed"],
                                           amp=scaler.is_enabled())
                    improvement = False
                    if joint:
                        score = (val_metrics["visual"] + val_metrics["actions"]) / 2
                        val_metrics["joint_selection"] = score
                        improvement = score < best
                        if improvement:
                            best, best_step, bad = score, step, 0
                        else:
                            bad += 1
                    save_inspection = inspect_now or step in milestones
                    checkpoint(keep_best=improvement, inspection_metrics=val_metrics if save_inspection else None)
                    interval_finished = time.perf_counter()
                    steps_per_sec = (step - interval_start_step) / (interval_finished - interval_started)
                    monitor.update_meta(phase="joint_flow" if joint else "goal_and_steps",
                                        best_step=best_step, checks_without_improvement=bad)
                    monitor.log(step, {
                        **{f"train/{key}": float(value / interval_count) for key, value in sums.items()},
                        **{f"val/{key}": value for key, value in val_metrics.items()},
                        # 调度器此时已指向下一步。新对照记录本次用于更新的学习率。
                        "lr": used_lr if dual else schedule.get_last_lr()[0],
                        "steps_per_sec": steps_per_sec,
                    })
                    print(f"Update {step}: { {key: round(value, 5) for key, value in val_metrics.items()} }", flush=True)
                    sums, interval_count = {}, 0
                    interval_started, interval_start_step = interval_finished, step
                    if inspect_now:
                        artifact = f"inspection_{step}.pt"
                        monitor.finish("paused", summary={
                            "paused_at_step": step, "reason": "checkpoint_inspection", "checkpoint": artifact,
                        })
                        print(f"Inspection checkpoint saved: {artifact}.", flush=True)
                        return PAUSE_EXIT
            else:
                if dual:
                    rng.bit_generator.state = sample_state
                    if args.device == "cuda":
                        torch.cuda.set_rng_state(noise_state)
                    else:
                        torch.set_rng_state(noise_state)
                skipped += 1
                if skipped > 32:
                    raise FloatingPointError("Too many consecutive FP16 updates skipped.")
            if stop_requested or pause_requested() == "now":
                checkpoint()
                monitor.finish("paused", summary={"paused_at_step": step})
                return PAUSE_EXIT

        checkpoint()
        status = "early_stopped" if early_stopping and bad >= settings["patience"] else "done"
        monitor.finish(status, summary={"steps_run": step, "best_step": best_step})
        return 0
    except BaseException as error:
        monitor.finish("failed", summary={"error": str(error), "steps_run": step})
        raise


def main():
    """解析训练或续训参数，检查数据与显存，取得运行锁后进入正式训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=LEARNING / "configs/route-one.yaml")
    parser.add_argument("--subgoals", type=Path, required=True)
    parser.add_argument("--run-name")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--microbatch", type=int, choices=(1, 2, 4, 16, 32))
    parser.add_argument("--group-by-length", action="store_true",
                        help="Pack similar lengths within each optimizer update.")
    parser.add_argument("--validation-batch", type=int, choices=(1, 2, 4, 16, 32))
    parser.add_argument("--inspect-at", type=int, default=0,
                        help="Validate, save an inspection checkpoint and pause at this update.")
    parser.add_argument("--check-only", action="store_true", help="Disposable forward/backward memory check.")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.run_name = args.run_name or config.get("run", {}).get("name", "supervised-seed7")
    if Path(args.run_name).name != args.run_name or args.run_name in {"", ".", ".."}:
        parser.error("--run-name must be one directory name.")
    require_training_confirmation(config)
    settings = config["train"]
    # 未确认 Muon 学习率时，在加载数据、显存试更新和创建训练目录之前明确拦住。
    validate_optimizer_settings(settings)
    args.microbatch = args.microbatch or settings["microbatch"]
    args.validation_batch = args.validation_batch or settings.get("validation_batch", args.microbatch)
    args.group_by_length = args.group_by_length or settings.get("group_by_length", False)
    if config.get("run", {}).get("stage") == DIAGNOSTIC_STAGE:
        diagnostic = config["diagnosis"]
        if not (args.inspect_at == diagnostic["actual_update_budget"] == diagnostic["inspect_at_update"] == 5000
                and settings["max_steps"] == diagnostic["learning_rate_schedule_horizon"] == 30000
                and args.run_name == config["run"]["name"] and not args.check_only):
            parser.error("本对照仅允许独立目录、原30000次日程及 --inspect-at 5000，不做额外显存试更新。")
    if config.get("run", {}).get("stage") == DUAL_STAGE:
        if (args.run_name != config["run"]["name"] or args.inspect_at or args.check_only
                or args.microbatch != settings["microbatch"] or args.validation_batch != settings["validation_batch"]):
            parser.error("使用双视角专用目录和预算。无更新检查请用 check_dual_view.py。")
    if not 0 <= args.inspect_at <= settings["max_steps"]:
        parser.error("Inspection update is outside the training budget.")
    if settings["effective_batch"] % args.microbatch:
        parser.error("Microbatch must divide the approved effective batch.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("The approved GPU training device is unavailable.")
    torch.manual_seed(settings["seed"])
    train, val, normalizer, metadata = load_configured_samplers(config, args.subgoals, args.device)

    if args.check_only:
        size = check_microbatch(config, train, args.device, args.microbatch)
        print(f"APPROVED_MICROBATCH={size}", flush=True)
        return 0

    run_dir = LAB / "outputs/route-one" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return run_training(args, config, train, val, normalizer, metadata, run_dir)


if __name__ == "__main__":
    sys.exit(main())
