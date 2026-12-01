"""Real CPU safetensors and optimizer/RNG restore checks; no optimizer step."""
from __future__ import annotations
import copy
import json
from pathlib import Path
import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn
from safetensors.torch import save_model
from flowvla_rl.checkpointing import (save_training_checkpoint, restore_training_state, file_sha256)
from flowvla_rl.reference import fixed_reference_from_sft, shared_vlm_parameter_count


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.vlm_with_expert = nn.Module()
        self.model.vlm_with_expert.vlm = nn.Linear(3,3)
        self.model.vlm_with_expert.lm_expert = nn.Linear(3,3)
        self.model.state_proj = nn.Linear(3,3)
        self.model.action_out_proj = nn.Linear(3,3)
        self.model.vlm_with_expert.vlm.requires_grad_(False)
        self.model.state_proj.requires_grad_(False)

    def save_pretrained(self, directory):
        directory = Path(directory)
        save_model(self, str(directory/"model.safetensors"))
        (directory/"config.json").write_text("{}")


class Processor:
    def __init__(self,name,fail=False):
        self.name,self.fail=name,fail

    def save_pretrained(self,directory):
        if self.fail:
            raise RuntimeError("processor save failed")
        (Path(directory)/(self.name+".json")).write_text("{}")


def setup_case(tmp_path):
    torch.manual_seed(7)
    policy=TinyPolicy()
    sft=tmp_path/"sft"
    sft.mkdir()
    policy.save_pretrained(sft)
    runtime=SimpleNamespace(policy=policy,preprocessor=Processor("pre"),postprocessor=Processor("post"))
    optimizer=torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=1e-6,foreach=False)
    # Existing optimizer history is assigned directly, without backward or step.
    for p in optimizer.param_groups[0]["params"]:
        optimizer.state[p]={"step":torch.tensor(2.),"exp_avg":torch.full_like(p,.125),
                            "exp_avg_sq":torch.full_like(p,.0625)}
    return runtime,optimizer,sft,file_sha256(sft/"model.safetensors")


def save_case(tmp_path):
    runtime,optimizer,sft,sha=setup_case(tmp_path)
    target=tmp_path/"checkpoint"
    progress={"completed_updates":2,"attempted_groups":4,"episodes":16,
              "next_policy_seed":100033,"group_manifest":[0,1,2,3]}
    extra={"pending_groups":0,"training_contract":{"eta":.4,"task_ids":[0]}}
    save_training_checkpoint(runtime,optimizer,target,progress=progress,
                             reference_checkpoint=sft,reference_sha256=sha,extra=extra)
    return runtime,optimizer,sft,sha,target,progress,extra


def restore(optimizer,target,policy,sft,sha,**kwargs):
    return restore_training_state(optimizer,target,policy=policy,
                                  expected_reference_checkpoint=sft,
                                  expected_reference_sha256=sha,**kwargs)


def test_optimizer_progress_and_all_cpu_rng_roundtrip(tmp_path):
    random.seed(17);np.random.seed(17)
    runtime,optimizer,sft,sha,target,progress,extra=save_case(tmp_path)
    expected=(random.random(),np.random.random(),torch.rand(5))
    random.seed(99);np.random.seed(99);torch.manual_seed(99)
    policy=copy.deepcopy(runtime.policy)
    resumed=torch.optim.AdamW([p for p in policy.parameters() if p.requires_grad],lr=.3,foreach=False)
    saved=restore(resumed,target,policy,sft,sha)
    actual=(random.random(),np.random.random(),torch.rand(5))
    assert expected[0]==actual[0] and expected[1]==actual[1]
    assert torch.equal(expected[2],actual[2])
    assert saved["progress"]==progress and saved["extra"]==extra
    assert saved["optimizer_state_restored"] and saved["rng_restored"]
    assert saved["simulator_state_saved"] is False
    assert "optimizer" not in saved  # no retained second CPU moments copy
    assert resumed.param_groups[0]["lr"]==optimizer.param_groups[0]["lr"]
    for p,q in zip(optimizer.param_groups[0]["params"],resumed.param_groups[0]["params"],strict=True):
        assert all(torch.equal(optimizer.state[p][k],resumed.state[q][k])
                   for k in ("step","exp_avg","exp_avg_sq"))
    assert not torch.cuda.is_initialized()


def test_restore_rng_false_keeps_current_stream(tmp_path):
    runtime,_,sft,sha,target,_,_=save_case(tmp_path)
    torch.manual_seed(123);before=torch.get_rng_state().clone()
    optimizer=torch.optim.AdamW([p for p in runtime.policy.parameters() if p.requires_grad])
    state=restore(optimizer,target,runtime.policy,sft,sha,restore_rng=False)
    assert torch.equal(before,torch.get_rng_state())
    assert not state["rng_restored"]


def test_optimizer_order_is_checked_even_for_equal_shape_parameters(tmp_path):
    runtime,_,sft,sha,target,_,_=save_case(tmp_path)
    params=[p for p in runtime.policy.parameters() if p.requires_grad]
    params[0],params[2]=params[2],params[0]
    optimizer=torch.optim.AdamW(params)
    with pytest.raises(ValueError,match="names/order"):
        restore(optimizer,target,runtime.policy,sft,sha)
    assert not optimizer.state


def test_current_model_must_have_loaded_checkpoint_values(tmp_path):
    runtime,_,sft,sha,target,_,_=save_case(tmp_path)
    with torch.no_grad():
        runtime.policy.model.action_out_proj.bias.add_(1)
    optimizer=torch.optim.AdamW([p for p in runtime.policy.parameters() if p.requires_grad])
    with pytest.raises(ValueError,match="value/dtype"):
        restore(optimizer,target,runtime.policy,sft,sha)
    assert not optimizer.state


def test_reference_identity_and_precision_are_checked(tmp_path):
    runtime,_,sft,sha,target,_,_=save_case(tmp_path)
    optimizer=torch.optim.AdamW([p for p in runtime.policy.parameters() if p.requires_grad])
    with pytest.raises(ValueError,match="precision"):
        restore(optimizer,target,runtime.policy,sft,sha,expected_precision="legacy")
    other=tmp_path/"other-sft";other.mkdir();runtime.policy.save_pretrained(other)
    with pytest.raises(ValueError,match="identity"):
        restore(optimizer,target,runtime.policy,other,file_sha256(other/"model.safetensors"))
    with pytest.raises(ValueError,match="SHA256"):
        restore_training_state(optimizer,target,policy=runtime.policy,
                               expected_reference_checkpoint=sft)


def test_incomplete_and_corrupt_checkpoint_are_rejected(tmp_path):
    runtime,_,sft,sha,target,_,_=save_case(tmp_path)
    optimizer=torch.optim.AdamW([p for p in runtime.policy.parameters() if p.requires_grad])
    incomplete=tmp_path/"incomplete";incomplete.mkdir()
    with pytest.raises(ValueError,match="Incomplete"):
        restore(optimizer,incomplete,runtime.policy,sft,sha)
    with (target/"training_state.pt").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError,match="checksum/size"):
        restore(optimizer,target,runtime.policy,sft,sha)


def test_save_rejects_overwrite_pending_and_live_gradients(tmp_path):
    runtime,optimizer,sft,sha,target,_,_=save_case(tmp_path)
    with pytest.raises(FileExistsError):
        save_training_checkpoint(runtime,optimizer,target,progress={"completed_updates":2},reference_checkpoint=sft,
                                 reference_sha256=sha)
    with pytest.raises(ValueError,match="pending"):
        save_training_checkpoint(runtime,optimizer,tmp_path/"pending",progress={"completed_updates":2},reference_checkpoint=sft,
                                 reference_sha256=sha,extra={"pending_groups":1})
    next(p for p in runtime.policy.parameters() if p.requires_grad).grad=torch.ones(3,3)
    with pytest.raises(ValueError,match="gradients"):
        save_training_checkpoint(runtime,optimizer,tmp_path/"gradient",progress={"completed_updates":2},reference_checkpoint=sft,
                                 reference_sha256=sha)


def test_partial_save_never_publishes_complete_checkpoint(tmp_path):
    runtime,optimizer,sft,sha=setup_case(tmp_path)
    runtime.postprocessor=Processor("post",fail=True)
    target=tmp_path/"failed"
    with pytest.raises(RuntimeError,match="processor save"):
        save_training_checkpoint(runtime,optimizer,target,progress={"completed_updates":2},reference_checkpoint=sft,
                                 reference_sha256=sha)
    assert not target.exists()
    partials=list(tmp_path.glob("failed.partial-*"))
    assert len(partials)==1 and not (partials[0]/"checkpoint.json").exists()


def test_fp32_checkpoint_rejects_bf16_optimizer_moments(tmp_path):
    runtime,optimizer,sft,sha=setup_case(tmp_path)
    next(iter(optimizer.state.values()))["exp_avg"]=torch.ones(3,3,dtype=torch.bfloat16)
    with pytest.raises(ValueError,match="moments"):
        save_training_checkpoint(runtime,optimizer,tmp_path/"bad-moments",progress={"completed_updates":2},
                                 reference_checkpoint=sft,reference_sha256=sha)


def test_reference_restores_sft_expert_and_shares_only_verified_vlm(tmp_path):
    runtime,_,sft,sha=setup_case(tmp_path)
    original=copy.deepcopy(runtime.policy)
    with torch.no_grad():
        for p in runtime.policy.parameters():
            if p.requires_grad:p.add_(3)
    ref=fixed_reference_from_sft(runtime.policy,sft,expected_sha256=sha)
    assert shared_vlm_parameter_count(runtime.policy.model,ref)==12
    for name,p in ref.named_parameters():
        assert torch.equal(p,dict(original.model.named_parameters())[name])
        assert not p.requires_grad
        current=dict(runtime.policy.model.named_parameters())[name]
        if not name.startswith("vlm_with_expert.vlm."):
            assert p is not current
    assert not ref.training
    assert not torch.equal(ref.vlm_with_expert.lm_expert.weight,
                           runtime.policy.model.vlm_with_expert.lm_expert.weight)


@pytest.mark.parametrize("target",["vlm","state"])
def test_reference_rejects_changed_frozen_prefix(tmp_path,target):
    runtime,_,sft,sha=setup_case(tmp_path)
    module=runtime.policy.model.vlm_with_expert.vlm if target=="vlm" else runtime.policy.model.state_proj
    with torch.no_grad():module.weight.add_(1)
    with pytest.raises(ValueError,match="frozen prefix"):
        fixed_reference_from_sft(runtime.policy,sft,expected_sha256=sha)


def test_reference_rejects_wrong_sha_trainable_vlm_and_half_trainables(tmp_path):
    runtime,_,sft,sha=setup_case(tmp_path)
    with pytest.raises(ValueError,match="SHA256"):
        fixed_reference_from_sft(runtime.policy,sft)
    runtime.policy.model.vlm_with_expert.vlm.weight.requires_grad_(True)
    with pytest.raises(ValueError,match="VLM must be frozen"):
        fixed_reference_from_sft(runtime.policy,sft,expected_sha256=sha)
    runtime.policy.model.vlm_with_expert.vlm.weight.requires_grad_(False)
    for p in runtime.policy.parameters():
        if p.requires_grad:p.data=p.data.to(torch.bfloat16)
    with pytest.raises(ValueError,match="FP32 current"):
        fixed_reference_from_sft(runtime.policy,sft,expected_sha256=sha)


def _tamper_state(target, mutation):
    path=target/"training_state.pt"
    state=torch.load(path,map_location="cpu",weights_only=False)
    mutation(state)
    torch.save(state,path)
    marker=json.loads((target/"checkpoint.json").read_text())
    marker["files"]["training_state.pt"]={"bytes":path.stat().st_size,"sha256":file_sha256(path)}
    (target/"checkpoint.json").write_text(json.dumps(marker))


def _break_adamw(state,case):
    payload=state["optimizer"]
    key=payload["param_groups"][0]["params"][0]
    item=payload["state"][key]
    if case=="missing_state":del payload["state"][key]
    elif case=="extra_state":payload["state"][99999]=copy.deepcopy(item)
    elif case=="missing_moment":del item["exp_avg"]
    elif case=="missing_step":del item["step"]
    elif case=="bad_shape":item["exp_avg"]=torch.zeros(1)
    elif case=="nan_moment":item["exp_avg"].view(-1)[0]=float("nan")
    elif case=="inf_moment":item["exp_avg_sq"].view(-1)[0]=float("inf")
    elif case=="negative_variance":item["exp_avg_sq"].view(-1)[0]=-1
    elif case=="wrong_dtype":item["exp_avg"]=item["exp_avg"].double()
    elif case=="nan_step":item["step"]=torch.tensor(float("nan"))
    elif case=="inf_step":item["step"]=torch.tensor(float("inf"))
    elif case=="negative_step":item["step"]=torch.tensor(-1.)
    elif case=="zero_step":item["step"]=torch.tensor(0.)
    elif case=="fractional_step":item["step"]=torch.tensor(.5)
    elif case=="vector_step":item["step"]=torch.tensor([2.])
    elif case=="string_step":item["step"]="2"
    elif case=="duplicate_ids":payload["param_groups"][0]["params"][1]=key
    elif case=="short_group":payload["param_groups"][0]["params"].pop()
    elif case=="empty_history":payload["state"].clear()
    elif case=="string_moment":item["exp_avg"]="invalid"
    elif case=="non_dict_state":payload["state"][key]=None
    elif case=="bool_state_id":
        value=payload["state"].pop(1);payload["state"][True]=value
    elif case=="missing_amsgrad":
        payload["param_groups"][0]["amsgrad"]=True
    else:raise AssertionError(case)


@pytest.mark.parametrize("case",[
    "missing_state","extra_state","missing_moment","missing_step","bad_shape",
    "nan_moment","inf_moment","negative_variance","wrong_dtype","nan_step",
    "inf_step","negative_step","zero_step","fractional_step","vector_step",
    "string_step","duplicate_ids","short_group","empty_history","missing_amsgrad",
    "string_moment","non_dict_state","bool_state_id"
])
def test_restore_rejects_corrupt_history_before_loading_optimizer(tmp_path,case):
    runtime,_,sft,sha,target,_,_=save_case(tmp_path)
    _tamper_state(target,lambda state:_break_adamw(state,case))
    optimizer=torch.optim.AdamW([p for p in runtime.policy.parameters() if p.requires_grad])
    rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        restore(optimizer,target,runtime.policy,sft,sha)
    assert not optimizer.state
    assert torch.equal(torch.get_rng_state(),rng)


@pytest.mark.parametrize("case",["missing_state","missing_moment","nan_moment","bad_shape","zero_step"])
def test_save_rejects_invalid_live_adamw_history(tmp_path,case):
    runtime,optimizer,sft,sha=setup_case(tmp_path)
    if case=="missing_state":optimizer.state.pop(next(iter(optimizer.state)))
    else:
        item=next(iter(optimizer.state.values()))
        if case=="missing_moment":del item["exp_avg"]
        elif case=="nan_moment":item["exp_avg"].view(-1)[0]=float("nan")
        elif case=="bad_shape":item["exp_avg"]=torch.zeros(1)
        elif case=="zero_step":item["step"]=torch.tensor(0.)
    target=tmp_path/"bad-live"
    with pytest.raises(ValueError):
        save_training_checkpoint(runtime,optimizer,target,progress={"completed_updates":2},
                                 reference_checkpoint=sft,reference_sha256=sha)
    assert not target.exists()


@pytest.mark.parametrize("bad_value",[float("nan"),float("inf")])
def test_save_rejects_nonfinite_model_before_publishing(tmp_path,bad_value):
    runtime,optimizer,sft,sha=setup_case(tmp_path)
    with torch.no_grad():runtime.policy.model.action_out_proj.weight[0,0]=bad_value
    target=tmp_path/"bad-model"
    with pytest.raises(ValueError,match="nonfinite model"):
        save_training_checkpoint(runtime,optimizer,target,progress={"completed_updates":2},
                                 reference_checkpoint=sft,reference_sha256=sha)
    assert not target.exists()


def test_zero_update_checkpoint_requires_completely_empty_optimizer(tmp_path):
    runtime,optimizer,sft,sha=setup_case(tmp_path)
    with pytest.raises(ValueError,match="completely empty"):
        save_training_checkpoint(runtime,optimizer,tmp_path/"bad-zero",progress={"completed_updates":0},
                                 reference_checkpoint=sft,reference_sha256=sha)
    optimizer.state.clear()
    target=tmp_path/"zero"
    save_training_checkpoint(runtime,optimizer,target,progress={"completed_updates":0},
                             reference_checkpoint=sft,reference_sha256=sha)
    resumed=torch.optim.AdamW([p for p in runtime.policy.parameters() if p.requires_grad])
    state=restore(resumed,target,runtime.policy,sft,sha)
    assert state["progress"]["completed_updates"]==0 and not resumed.state


@pytest.mark.parametrize("count",[-1,.5,True,None])
def test_invalid_completed_update_count_is_rejected(tmp_path,count):
    runtime,optimizer,sft,sha=setup_case(tmp_path)
    with pytest.raises(ValueError,match="completed_updates"):
        save_training_checkpoint(runtime,optimizer,tmp_path/"bad-count",progress={"completed_updates":count},
                                 reference_checkpoint=sft,reference_sha256=sha)
