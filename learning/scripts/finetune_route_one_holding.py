"""按已确认配置微调读取持物判断的联合主模型；冻结判断器与视觉缓存，保存完整状态，准备阶段绝不触发关机。"""

import argparse
import fcntl
import json
import math
import shutil
import signal
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

LEARNING = Path(__file__).resolve().parents[1]
LAB = LEARNING.parent/"wm-robot-lab"
sys.path.insert(0,str(LEARNING/"src"))
from holding_conditioned_transformer import HoldingConditionedJointTransformer
from holding_joint_data import connect_holding_predictions
from holding_data import file_digest, write_json
from recovery_joint_data import attach_recovery
from run_monitor import PAUSE_EXIT, RunLogger
from train_route_one import evaluate, load_samplers, optimizer_for, save_atomic, train_update


def require_approval(config):
    """要求数据、输入及配方三项已确认，防止候选配置或准备任务误启动正式训练。"""
    approval=config["approval"]
    if (approval["status"]!="confirmed_by_user" or
            not all(approval[key] is True for key in ("data","holding_condition","training_recipe"))):
        raise ValueError("本轮数据、持物输入与微调配方尚未全部确认，不能开训。")
    if config["data"].get("recovery_prepared"):
        for key in ("recovery_data", "recovery_sampling", "recovery_evaluation", "training_recipe"):
            if approval.get(key) is not True:
                raise ValueError("补抓数据、采样比例、恢复评估与本轮配方必须一次确认，当前不能开训。")
        if config["completion"]["shutdown_windows_after_success"] is not False:
            raise ValueError("用户已撤销关机，本轮必须保持关闭关机安排。")
        evidence=config["evaluation"]
        qualified=Path(evidence["qualified_manifest"])
        if not qualified.is_file() or file_digest(qualified)!=evidence.get("qualified_manifest_sha256"):
            raise ValueError("恢复开发／测试现场尚未按确认规则核验并锁定，不能抢先开训。")
        qualification=json.loads(qualified.read_text())
        if (qualification.get("status")!="qualified_frozen_before_policy_runs" or
                {int(row["task"]) for row in qualification["development_cases"]}!={34,38}):
            raise ValueError("两个任务均需至少一个已核对的恢复开发现场；不足时须报告，禁止自动补造。")
    if config["holding"]["frozen"] is not True:
        raise ValueError("用户已选冻结腕部判断器，不能自动联训小头。")


def load_connected_data(config, device):
    """核对原完整示教、标准化和持物分数；仅按显式配置附加独立补抓窗口。"""
    baseline=Path(config["baseline"]["checkpoint"])
    if file_digest(baseline)!=config["baseline"]["sha256"]:
        raise ValueError("9000次主模型摘要不符。")
    checkpoint=torch.load(baseline,map_location="cpu",weights_only=False)
    if checkpoint["step"]!=9000:
        raise ValueError("本轮必须从用户选中的9000次权重开始。")
    train,val,norm,metadata=load_samplers(Path(config["data"]["subgoals"]),device)
    if norm.state_dict()!=checkpoint["normalizer"]:
        raise ValueError("本轮主模型标准化不得变化。")
    expected=config["data"]
    if (len(train.seqs)!=expected["expected_train_episodes"] or
            len(val.seqs)!=expected["expected_development_episodes"] or
            len(train)!=expected["expected_train_windows"] or
            len(val)!=expected["expected_development_windows"]):
        raise ValueError("本轮完整示教或窗口范围与确认配置不一致。")
    holding_path = Path(config["holding"]["checkpoint"])
    if file_digest(holding_path) != config["holding"]["sha256"]:
        raise ValueError("冻结腕部最佳权重摘要不匹配。")
    train,val,holding_snapshot=connect_holding_predictions(
        train,val,normalizer=norm,holding_checkpoint=config["holding"]["checkpoint"],
        lower=config["holding"]["lower"],upper=config["holding"]["upper"])
    if config["data"].get("recovery_prepared"):
        train,val,recovery_snapshot=attach_recovery(train,val,norm,config)
        holding_snapshot={**holding_snapshot,"recovery":recovery_snapshot,
                          "new_action_labels":recovery_snapshot["new_action_labels"]}
    return checkpoint,train,val,norm,metadata,holding_snapshot


def train(config, config_path, output, device):
    """先验第0次接入基线，按固定配方更新与验证；无改善或到上限结束，暂停／失败单独记录。"""
    require_approval(config)
    if config["train"]["goal_only_steps"]!=0 or config["train"]["lr_schedule"]!="constant":
        raise ValueError("本入口执行直接联合监督和固定学习率，其他配方须另行实现。")
    output.mkdir(parents=True,exist_ok=False)
    lock=(output/".lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    settings=config["train"]
    early_stopping=settings.get("early_stopping_enabled",True)
    if early_stopping and settings["patience"]<1:
        raise ValueError("启用早停时必须给出正整数耐心次数。")
    torch.set_num_threads(1)
    torch.manual_seed(settings["seed"])
    rng=np.random.default_rng(settings["seed"])
    baseline,train_data,validation,norm,metadata,holding_snapshot=load_connected_data(config,device)
    model=HoldingConditionedJointTransformer(
        **config["model"],text_width=train_data.instruction.tokens.shape[-1]).to(device)
    model.load_baseline_state(baseline["model"])
    optimizer,scaler=optimizer_for(model,settings,device=="cuda" and settings["amp"])
    runtime_config={**config,"labels":baseline["snapshot"]["config"]["labels"],
                    "eval":baseline["snapshot"]["config"]["eval"]}
    sources=[Path(__file__),LEARNING/"src/holding_conditioned_transformer.py",
             LEARNING/"src/holding_joint_data.py",LEARNING/"src/recovery_joint_data.py",LEARNING/"src/route_one_flow.py",
             LEARNING/"src/joint_transformer.py",LEARNING/"scripts/train_route_one.py"]
    snapshot={
        "architecture":"holding_conditioned_joint_transformer","config":runtime_config,
        "approved_config_sha256":file_digest(config_path),"baseline_sha256":config["baseline"]["sha256"],
        "baseline_update":9000,"normalizer":norm.state_dict(),"holding":holding_snapshot,
        "labels_sha256":file_digest(config["data"]["subgoals"]),
        "replay_manifest_sha256":file_digest(config["data"]["replays"]),
        "source_sha256":{str(p):file_digest(p) for p in sources},
        "holding_model_instantiated_for_training":False,"new_action_labels":holding_snapshot["new_action_labels"],
    }
    for path in sources:
        shutil.copy2(path,output/path.name)
    shutil.copy2(config_path,output/"config.yaml")
    write_json(output/"protocol.json",snapshot)
    monitor=RunLogger("route-one-holding/"+output.name,settings["max_additional_steps"],
        unit="次新增更新",group="路线一持物接入微调",
        meta={"output":str(output),"baseline_update":9000,"frozen_holding_judge":True,
              "train_windows":len(train_data),"development_windows":len(validation),
              "lr":settings["lr"],"patience":settings["patience"],
              "shutdown_after_success_requested":config["completion"]["shutdown_windows_after_success"]})
    state={"step":0,"best_step":0,"best":float("inf"),"bad":0}
    paused=False
    started=time.perf_counter()
    history=[]
    def request_stop(*_):
        """终止信号只标记暂停，主循环在安全位置落盘，不把用户暂停当正常完成。"""
        nonlocal paused
        paused=True
    signal.signal(signal.SIGTERM,request_stop)
    signal.signal(signal.SIGINT,request_stop)

    def save(keep_best=False):
        """同时保存模型、优化器、缩放器和随机状态；best可以保留未改善时的第0次基线。"""
        value={
            "model":model.state_dict(),"normalizer":norm.state_dict(),"snapshot":snapshot,
            "optimizer":optimizer.state_dict(),"scaler":scaler.state_dict(),
            "sample_rng":rng.bit_generator.state,"torch_rng":torch.get_rng_state(),
            "cuda_rng":torch.cuda.get_rng_state() if device=="cuda" else None,
            "step":state["step"],"baseline_step":9000,
            "best_step":state["best_step"],"best":state["best"],"bad":state["bad"],
            "elapsed":time.perf_counter()-started,
        }
        save_atomic(output/"latest.pt",value)
        if settings.get("save_each_validation",False) and state["step"]%settings["eval_every"]==0:
            save_atomic(output/f"step-{state['step']:06d}.pt",value)
        if keep_best:
            save_atomic(output/"best.pt",value)

    def validate(train_metrics=None):
        """以原固定随机流完整验证，并按视觉／动作flow均值决定是否存最优。"""
        values=evaluate(model,validation,settings["validation_batch"],True,
                        seed=settings["seed"],amp=scaler.is_enabled())
        score=(values["visual"]+values["actions"])/2
        if not math.isfinite(score):
            raise FloatingPointError("验证联合分数非有限。")
        improved=score<state["best"]
        if improved:
            state.update(best=score,best_step=state["step"],bad=0)
        else:
            state["bad"]+=1
        row={"additional_step":state["step"],"validation":values,"joint_selection":score,
             "new_best":improved,"checks_without_improvement":state["bad"],
             "elapsed":time.perf_counter()-started,"train":train_metrics or {}}
        history.append(row)
        write_json(output/"history.json",history)
        save(improved)
        metrics={"val/"+k:v for k,v in values.items()}
        metrics["val/joint_selection"]=score
        metrics.update({"train/"+k:v for k,v in (train_metrics or {}).items()})
        metrics["lr"]=settings["lr"]
        monitor.log(state["step"],metrics,note="刷新最好" if improved else
                    (f"连续{state['bad']}次验证未刷新，达到{settings['patience']}次结束" if early_stopping else
                     f"连续{state['bad']}次未刷新；本轮只记录，不依此提前结束"))
        print(json.dumps(row),flush=True)

    try:
        model.train()
        validate()
        sums,count={},0
        while state["step"]<settings["max_additional_steps"] and (not early_stopping or state["bad"]<settings["patience"]):
            if paused:
                break
            indices=rng.integers(0,len(train_data),settings["effective_batch"])
            applied,metrics=train_update(model,train_data,indices,settings["microbatch"],settings,
                                         optimizer,scaler,True,group_by_length=settings["group_by_length"])
            if not torch.stack(tuple(metrics.values())).isfinite().all():
                raise FloatingPointError("训练分项损失非有限，不能自动改配方续跑。")
            if not applied:
                continue
            state["step"]+=1
            count+=1
            for name,value in metrics.items():
                sums[name]=sums.get(name,0)+value
            monitor.progress(state["step"])
            if state["step"]%settings["eval_every"]==0 or state["step"]==settings["max_additional_steps"]:
                validate({name:float(value/count) for name,value in sums.items()})
                sums,count={},0
        save()
        status="paused" if paused else "early_stopped" if early_stopping and state["bad"]>=settings["patience"] else "done"
        reason="user_pause" if paused else "no_improvement" if status=="early_stopped" else "update_cap"
        final={
            "status":status,"reason":reason,"additional_steps":state["step"],
            "best_additional_step":state["best_step"],"best_joint_selection":state["best"],
            "initial_joint_selection":history[0]["joint_selection"],
            "last_joint_selection":history[-1]["joint_selection"],
            "seconds":time.perf_counter()-started,"main_baseline_sha256_after":file_digest(config["baseline"]["checkpoint"]),
            "frozen_holding_sha256_after":file_digest(config["holding"]["checkpoint"]),
            "best_sha256":file_digest(output/"best.pt"),"latest_sha256":file_digest(output/"latest.pt"),
            "shutdown_requested":config["completion"]["shutdown_windows_after_success"],
            "shutdown_triggered":False,"model_task_success_rate_measured":False,
            "early_stopping_enabled":early_stopping,"best_is_offline_candidate_pending_closed_loop":bool(config["data"].get("recovery_prepared")),
        }
        if final["main_baseline_sha256_after"]!=config["baseline"]["sha256"]:
            raise ValueError("原9000次主权重变化。")
        expected_holding=snapshot["holding"]["holding_source_sha256"][config["holding"]["checkpoint"]]
        if final["frozen_holding_sha256_after"]!=expected_holding:
            raise ValueError("冻结腕部判断器权重变化。")
        write_json(output/"summary.json",final)
        monitor.finish(status,summary=final)
        print(json.dumps(final),flush=True)
        return PAUSE_EXIT if paused else 0
    except BaseException as error:
        save()
        write_json(output/"error.json",{"error":str(error),"additional_steps":state["step"],"shutdown_triggered":False})
        monitor.finish("failed",summary={"error":str(error),"additional_steps":state["step"]})
        raise
    finally:
        lock.close()


def main():
    """仅在明确确认的配置下执行一次新目录训练；准备与本入口本身均不直接关机。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    args=parser.parse_args()
    config=yaml.safe_load(args.config.read_text())
    require_approval(config)
    return train(config,args.config,args.out,args.device)


if __name__=="__main__":
    raise SystemExit(main())
