"""核验恢复接管时的双相机真实历史、因果持物分数与首个计划；只重放既有前缀，不执行新策略动作。"""

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

LEARNING=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(LEARNING/"src"))
from collect_recovery_teacher_pilot import restore_context
from eval_route_one_closed_loop import EpisodeStart, run_episode
from holding_data import file_digest, write_json
from instruction import InstructionFeatures, encode_instructions
from prepare_holding_wrist_features import raw_spatial_features
from prepare_recovery_training import causal_probabilities
from route_one_holding_runner import (RouteOneHoldingRunner, make_holding_env,
                                     prepare_holding_recovery_start, validate_recovery_history)


def check(config_path, report):
    """用锁定的首个开发现场核对历史与在线概率，保持仿真接管状态和所有权重不变。"""
    config=yaml.safe_load(config_path.read_text())
    qualified=Path(config["evaluation"]["qualified_manifest"])
    assert file_digest(qualified)==config["evaluation"]["qualified_manifest_sha256"]
    row=json.loads(qualified.read_text())["development_cases"][0]
    with np.load(row["context_file"],allow_pickle=False) as saved:
        history={key:saved[key] for key in saved.files}
    validate_recovery_history(history)
    rejected=0
    for altered in ({**history,"objects":np.zeros((1,3))},
                    {**history,"actions":history["actions"][:-1]}):
        try:validate_recovery_history(altered)
        except ValueError:rejected+=1
    assert rejected==2
    old_best=LEARNING.parent/"wm-robot-lab/outputs/route-one-holding/holding-conditioned-seed7-20261126/best.pt"
    checkpoint=torch.load(old_best,map_location="cpu",weights_only=False)
    assert checkpoint["step"]==0
    torch.set_num_threads(1)
    task=yaml.safe_load((LEARNING/"configs/tasks.yaml").read_text())["tasks"][row["task"]]
    encoded=encode_instructions([task["language_dataset"]])
    instruction=InstructionFeatures(encoded.tokens.cuda(),encoded.mask.cuda())
    runner=RouteOneHoldingRunner(checkpoint,instruction.tokens.shape[-1],"cuda",over_32="cap")
    env,initials=make_holding_env(row["task"])
    try:
        case=SimpleNamespace(task=row["task"],failure_file=row["failure_file"],branch_frame=row["branch_frame"])
        source={"episode":str(row["episode"]),"t":str(row["branch_start"]),
                "init":str(row["initial_state"]),"layout_seed":str(row["layout_seed"])}
        recorder,_=restore_context(case,source,env,initials)
        for name,current in (("states",recorder.states),("actions",recorder.actions)):
            np.testing.assert_array_equal(history[name],np.asarray(current))
        rerender_differences={name:int(np.count_nonzero(history[name]!=np.asarray(current)))
                              for name,current in (("images",recorder.images),("wrist_images",recorder.wrist_images))}
        before=float(env.env.sim.data.time)
        generator=torch.Generator(device="cuda").manual_seed(config["train"]["seed"])
        start,offset=prepare_holding_recovery_start(runner,recorder.observation,history,instruction,generator)
        assert start.observation_history_initialized and offset==len(history["actions"])
        assert len(start.images)==8 and len(start.states)==8 and start.actions.shape==(7,7)
        np.testing.assert_array_equal(start.actions,history["actions"][-7:])
        assert len(runner.holding_history)==8
        assert float(env.env.sim.data.time)==before
        with torch.inference_mode():
            raw=torch.cat([raw_spatial_features(runner.observer,history["wrist_images"][first:first+32])
                           for first in range(0,len(history["states"]),32)]).cpu().numpy()
            expected=causal_probabilities(runner.holding.model,raw,history["states"],history["actions"],
                                          runner.norm,"cuda")[-8:]
        actual=np.asarray(runner.holding_history)[:,0]
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
        assert start.first_plan.actions is not None
        assert len(start.first_plan.actions)<=32 and np.isfinite(start.first_plan.actions).all()
        legacy=EpisodeStart(start.observation,start.images,start.states,start.actions,start.first_plan)
        try:
            run_episode(env,None,0,runner,instruction,generator,lambda *_:None,
                        start_context=legacy,observation_hook=lambda *_:None)
        except ValueError as error:
            assert "初始化真实腕部历史" in str(error)
        else:raise AssertionError("未初始化腕部历史的旧接管方式不应被允许。")
        result={"passed":True,"case_id":row["case_id"],"history_frames":len(history["states"]),
                "main_history_frames":8,"past_actions":7,"holding_history_frames":8,
                "absolute_handoff_step":offset,"first_plan_steps":len(start.first_plan.actions),
                "holding_probability_max_abs_difference":float(abs(actual-expected).max()),
                "locked_real_camera_history_reused":True,"rerender_different_pixel_channels":rerender_differences,
                "physical_state_and_actions_bitexact":True,"uninitialized_history_rejected":True,
                "invalid_history_fields_or_alignment_rejected":rejected,
                "simulation_time_unchanged_during_planning":True,
                "new_policy_actions_executed":0,"optimizer_updates":0,
                "qualified_manifest_sha256":file_digest(qualified),
                "baseline_sha256_unchanged":file_digest(config["baseline"]["checkpoint"])==config["baseline"]["sha256"],
                "holding_sha256_unchanged":file_digest(config["holding"]["checkpoint"])==config["holding"]["sha256"],
                "shutdown_requested":False,"source_sha256":file_digest(Path(__file__))}
        report.parent.mkdir(parents=True,exist_ok=True)
        write_json(report,result)
        print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    finally:env.close()


def main():
    """完成一次恢复接管接口检查，不执行模型恢复回合或训练。"""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--report",type=Path,required=True)
    args=parser.parse_args()
    check(args.config,args.report)


if __name__=="__main__":
    main()
