"""Run fixed Task1 ODE evaluation and a no-update SDE signal screen."""
import argparse
from collections import Counter
import hashlib
from importlib import util
import itertools
import json
import math
import os
from pathlib import Path
import random
import sys
import time


KIT = Path(__file__).resolve().parent
MANIFEST = KIT / "task1-init-states.json"
PROTOCOL = KIT / "task1-eval-protocol.json"
BASE_MODELS = ("SFT", "KL-S29")
TRAIN_SEED = int(os.environ.get("FOLLOWUP_TRAIN_SEED", "29"))
if TRAIN_SEED not in (29, 43):
    raise ValueError("Only the two predeclared Task1 training seeds are supported")
TRAINED = f"Task1-S{TRAIN_SEED}"


def need(condition, detail):
    if not condition:
        raise ValueError(detail)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_write(path, value, *, exclusive=False):
    with path.open("x" if exclusive else "w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False, default=str)
        stream.write("\n")


def raw_sha(array):
    return hashlib.sha256(str(array.shape).encode()+str(array.dtype).encode()+array.tobytes()).hexdigest()


def contract():
    split, protocol = load(MANIFEST), load(PROTOCOL)
    need((split["schema_version"],split["suite"],split["task_id"],split["pool_size"]) ==
         (1,"libero_object",1,50), "wrong initial-state manifest")
    for name, bounds in {"pilot":(0,3),"train":(3,30),"monitor":(30,40),"test":(40,50)}.items():
        need(split[name] == list(range(*bounds)), f"wrong {name} IDs")
    need((protocol["suite"],protocol["task_id"],protocol["sampler"],protocol["renderer"],
          protocol["policy_precision"],protocol["chunk"],protocol["denoise"],protocol["max_steps"]) ==
         ("libero_object",1,"ode","osmesa","fp32_trainable",50,10,280), "wrong evaluation protocol")
    need(tuple(protocol["models"]) == BASE_MODELS, "unexpected transferred checkpoint set")
    need(protocol["seed_sets"] == {"pilot":[42117],"monitor":[43117,44117],"test":[45117,46117]}, "wrong seeds")
    need(protocol["training_signal"]["train_ids"] == list(range(3,15)) and
         set(protocol["training_signal"]["train_ids"]) <= set(split["train"]), "signal split")
    return split, protocol


def verify_source(project):
    files = load(KIT / "task1-project-sha256.json")
    for name, digest in files.items():
        need(sha(project/name) == digest, f"source SHA mismatch: {project/name}")
    return files


def verify_assets(libero_root, protocol):
    name = protocol["asset_name"]
    paths = {kind: libero_root / f"{folder}/libero_object/{name}.{ext}" for kind,folder,ext in
             (("bddl","bddl_files","bddl"),("init","init_files","pruned_init"))}
    return verify_asset_files(paths,protocol)


def verify_asset_files(paths, protocol):
    observed = {}
    for kind,path in paths.items():
        actual = sha(path)
        need(actual == protocol[kind+"_sha256"], f"Task1 {kind} asset mismatch: {path}")
        observed[kind] = {"path":str(path),"sha256":actual}
    return observed


def trained_marker(checkpoint):
    marker_path = checkpoint/"checkpoint.json"
    marker = load(marker_path)
    run = checkpoint.parents[2]
    summary = load(run/"summary.json")
    audit = load(run/"audit-final.json")
    import yaml
    cfg = yaml.safe_load((run/"config.yaml").read_text())
    need(cfg["task_id_list"]==[1] and cfg["seed"]==TRAIN_SEED and cfg["group_size"]==4 and
         cfg["sampling_groups"]==60 and cfg["current_checkpoint"]==cfg["reference_checkpoint"] and
         cfg["resume"]=="" and cfg["kl_beta"]==0.01 and cfg["eta"]==0.4 and
         sha(run/"init-states.json")==sha(MANIFEST) and load(run/"status.json")["state"]=="complete",
         "wrong Task1 training input or final state")
    progress = summary["interaction_accounting"]
    need(Path(summary["final_checkpoint"]).resolve()==checkpoint.resolve() and
         summary["stopping_mode"]=="sampling_groups" and summary["attempted_groups"]==60 and
         summary["episodes"]==240 and summary["completed_updates"]>0 and
         checkpoint.parent.name==f"group_0060_update_{summary['completed_updates']:04d}", "wrong trained endpoint")
    need(all(audit.get(k) for k in ("frozen_unchanged","reference_unchanged","trainable_changed_since_start")) and
         progress.get("coverage_complete") and progress.get("high_water_verified") and
         not progress.get("integrity_error"), "training audit or journal incomplete")
    need(marker["boundary"]=="after_complete_group_empty_pending_next_explicit_group_reset", "wrong checkpoint boundary")
    expected=load(PROTOCOL)["models"]["SFT"]
    need(marker["reference"]["sha256"] == expected["model_sha256"], "SFT reference SHA differs")
    modelmeta=set(expected["metadata_sha256"])
    files=marker["files"]
    need(set(files)==modelmeta|{"model.safetensors","training_state.pt"}, "seven checkpoint members required")
    for name,spec in files.items():
        file=checkpoint/name
        need(file.stat().st_size==spec["bytes"] and sha(file)==spec["sha256"], f"trained file SHA: {name}")
    return {"model_sha256":files["model.safetensors"]["sha256"],
            "metadata_sha256":{name:files[name]["sha256"] for name in sorted(modelmeta)},
            "marker_sha256":sha(marker_path),"training_summary_sha256":sha(run/"summary.json")}


def model_identity(model, checkpoint, protocol):
    if model==TRAINED:
        identity=trained_marker(checkpoint)
    else:
        expected=protocol["models"][model]
        identity={k:expected[k] for k in ("model_sha256","metadata_sha256")}
        for name,digest in {**identity["metadata_sha256"],"model.safetensors":identity["model_sha256"]}.items():
            need(sha(checkpoint/name)==digest, f"{model}: SHA mismatch in {name}")
    return {"model":model,"checkpoint":str(checkpoint),**identity}


def preflight(project, checkpoint, vlm, model, protocol):
    sources=verify_source(project)
    location=util.find_spec("libero")
    need(location is not None and location.submodule_search_locations, "hf-libero unavailable")
    assets=verify_assets(Path(next(iter(location.submodule_search_locations)))/"libero",protocol)
    vlm_files={name:sha(vlm/name) for name in ("config.json","tokenizer.json","tokenizer_config.json")}
    return {"model_identity":model_identity(model,checkpoint,protocol),"sources":sources,
            "asset_identity":assets,"local_vlm_sha256":vlm_files}


def task_pool(runtime, protocol):
    import numpy as np
    base=runtime.env.envs[0].unwrapped
    states=np.asarray(base._init_states)
    need(len(states)==50 and states.ndim>=2 and np.isfinite(states).all(), "expected physical 50-state pool")
    hashes=[raw_sha(row) for row in states]
    need(len(set(hashes))==50, "duplicate physical initial states in Task1 pool")
    description=runtime.env.call("task_description")
    text=" ".join(" ".join(map(str,description)).lower().replace("_"," ").split())
    need(runtime.task_id==1 and protocol["target_phrase"] in text, "wrong task or prompt: "+text)
    return {"task_id":1,"prompt":text,"shape":list(states.shape),"dtype":str(states.dtype),
            "state_sha256":hashes,"pool_array_sha256":raw_sha(states)}


def run_eval(args, split, protocol, identity, runtime, original):
    import numpy as np
    from flowvla_rl.libero_rollout import capture_control_state
    if args.split=="test":
        locked=load(args.selection)
        need(locked["protocol_sha256"]==sha(PROTOCOL) and locked["manifest_sha256"]==sha(MANIFEST)
             and locked["models"][args.model]==identity["model_identity"], "model changed after Test freeze")
    actual_pool=None
    raw_reset=original._reset_to_initial_state
    real_predict=runtime.policy.predict_action_chunk
    rows=[]
    frozen_rows = KIT / "historical" / args.split / "SFT" / f"s{args.seed}" / "episodes.jsonl"
    archived = {row["init_state_id"]: row for row in
                (json.loads(line) for line in frozen_rows.read_text(encoding="utf-8").splitlines())}
    need(set(archived) == set(split[args.split]), "historical pair coverage")
    (args.out / "actions").mkdir()
    actual_step = runtime.env.step
    for j in split[args.split]:
        actions = []
        historical = archived[j]

        def traced_step(action, *call, **kwargs):
            captured = np.array(action, copy=True)
            need(captured.shape == (1, 7) and np.isfinite(captured).all(), "invalid executed action")
            result = actual_step(action, *call, **kwargs)
            actions.append(captured)
            return result
        evaluation_seed=args.seed
        reset_seed=evaluation_seed+j
        policy_seed=evaluation_seed+100000+j
        seen_reset=[]
        noise=[]
        first={}
        def checked_reset(rt,index,seed,*rest,**kwargs):
            nonlocal actual_pool
            need(rt is runtime and index==j and seed==reset_seed and not rest and not kwargs.get("soft",False),
                 "wrong evaluation reset arguments")
            obs,info=raw_reset(rt,index,seed,**kwargs)
            if actual_pool is None:
                actual_pool=task_pool(runtime,protocol)
                json_write(args.out/"pool.json",actual_pool)
            need(not runtime.env.envs[0].unwrapped._env.check_success(), "Task1 already successful at reset")
            first.update(observation_sha256=original.observation_digest(obs),
                         control_sha256=original.observation_digest(capture_control_state(rt)))
            need(first["observation_sha256"] == historical["observation_sha256"]
                 and first["control_sha256"] == historical["control_sha256"]
                 and actual_pool["state_sha256"][j] == historical["initial_state_sha256"]
                 and reset_seed == historical["reset_seed"] and policy_seed == historical["policy_seed"],
                 f"historical first-input guard failed for state {j}")
            seen_reset.append(j)
            return obs,info
        def traced_predict(*call,**kwargs):
            values=kwargs["noise"].detach().cpu().numpy()
            need(values.shape==(1,50,32) and np.isfinite(values).all(),"wrong ODE noise")
            score = raw_sha(values)
            archived_noise = historical["noise_hashes"]
            if len(noise) < len(archived_noise):
                need(score == archived_noise[len(noise)], "historical ODE noise prefix differs")
            noise.append(score)
            return real_predict(*call,**kwargs)
        original._reset_to_initial_state=checked_reset
        runtime.policy.predict_action_chunk=traced_predict
        runtime.env.step=traced_step
        start=time.perf_counter()
        try:
            ep=original.collect_ode_episode(runtime,init_state_id=j,reset_seed=reset_seed,policy_seed=policy_seed)
        finally:
            original._reset_to_initial_state=raw_reset
            runtime.policy.predict_action_chunk=real_predict
            runtime.env.step=actual_step
        need(seen_reset==[j] and ep["initial_observation_digest"]==first["observation_sha256"] and
             1<=ep["steps"]<=280 and ep["chunks"]==len(noise)==math.ceil(ep["steps"]/50),"invalid evaluation episode")
        row={"task_id":1,"model":args.model,"split":args.split,"evaluation_seed":evaluation_seed,"init_state_id":j,
             "reset_seed":reset_seed,"policy_seed":policy_seed,
             "initial_state_sha256":actual_pool["state_sha256"][j],**first,"noise_hashes":noise,
             "success":bool(ep["success"]),"steps":ep["steps"],"chunks":ep["chunks"],
             "seconds":time.perf_counter()-start}
        need(len(actions) == ep["steps"], "executed action count mismatch")
        array = np.stack(actions)
        action_path = args.out / "actions" / f"{j:02d}.npy"
        np.save(action_path, array, allow_pickle=False)
        row["action_file"] = action_path.relative_to(args.out).as_posix()
        row["action_file_sha256"] = sha(action_path)
        row["action_trace_sha256"] = raw_sha(array)
        rows.append(row)
        with (args.out/"episodes.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
        print(f"TASK1 {args.split} {args.model} seed={evaluation_seed} state={j} success={row['success']}",flush=True)
    return {"episodes":len(rows),"successes":sum(r["success"] for r in rows),
            "controlled_steps":sum(r["steps"] for r in rows),"episodes_sha256":sha(args.out/"episodes.jsonl")}


def run_signal(args, protocol, runtime):
    from flowvla_rl.libero_rollout import _reset_to_initial_state, collect_group
    signal=protocol["training_signal"]
    _reset_to_initial_state(runtime,signal["train_ids"][0],signal["base_seed"],soft=False)
    json_write(args.out/"pool.json",task_pool(runtime,protocol))
    runtime.policy.eval()
    groups=[]
    for index,j in enumerate(signal["train_ids"]):
        reset_seed=signal["base_seed"]+index
        policy_seed=signal["base_seed"]+100000+4*index
        episodes,_=collect_group(runtime,group_size=signal["group_size"],eta=signal["eta"],init_state_id=j,
                                reset_seed=reset_seed,policy_seed=policy_seed)
        rewards=[int(e.success) for e in episodes]
        row={"init_state_id":j,"reset_seed":reset_seed,"policy_seed_base":policy_seed,"rewards":rewards,
             "steps":[e.steps for e in episodes],
             "observations":[e.initial_observation_digest for e in episodes],
             "controls":[e.initial_control_digest for e in episodes]}
        groups.append(row)
        with (args.out/"groups.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
        print(f"TASK1_SDE_SIGNAL state={j} rewards={rewards}",flush=True)
    c=Counter("zero" if sum(g["rewards"])==0 else "all" if sum(g["rewards"])==4 else "mixed" for g in groups)
    return {"groups":len(groups),"episodes":4*len(groups),"controlled_steps":sum(sum(g["steps"]) for g in groups),
            "mixed_groups":c["mixed"],"all_failed_groups":c["zero"],"all_success_groups":c["all"],
            "signal_gate":c["mixed"]>=signal["minimum_mixed"],"gradient_updates":0}


def run(args, split, protocol, identity):
    need(os.environ.get("MUJOCO_GL")==os.environ.get("PYOPENGL_PLATFORM")=="osmesa","use OSMesa")
    if args.mode=="eval":
        need(args.seed in protocol["seed_sets"][args.split],"seed outside the frozen split")
        need(args.split!="test" or args.selection is not None,"freeze Test models first")
    else:
        need(args.model=="SFT","use original SFT for the SDE signal screen")
    sys.path[:0]=[str(args.project/"src"),str(args.project/"scripts")]
    import numpy as np
    import torch
    import eval_local_policy as original
    from capture_libero_observation import prepare_libero_config

    args.out.mkdir(parents=True,exist_ok=False)
    json_write(args.out/"config.json",{"mode":args.mode,"split":getattr(args,"split",None),
                "seed":getattr(args,"seed",None),"identity":identity,"protocol_sha256":sha(PROTOCOL),
                "manifest_sha256":sha(MANIFEST),"python":sys.version,"torch":torch.__version__,
                "device":args.device,"renderer":"osmesa","selection_sha256":sha(args.selection) if
                getattr(args,"selection",None) else None})
    runtime=None
    try:
        seed=getattr(args,"seed",None) or protocol["training_signal"]["base_seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        cfg=prepare_libero_config()
        config_root=Path(cfg["config_path"])
        import yaml
        lib_cfg=yaml.safe_load(config_root.read_text())
        name=protocol["asset_name"]
        verify_asset_files({"bddl":Path(lib_cfg["bddl_files"])/f"libero_object/{name}.bddl",
                            "init":Path(lib_cfg["init_states"])/f"libero_object/{name}.pruned_init"},protocol)
        runtime=original.make_runtime(str(args.checkpoint),"libero_object",task_id=1,device=args.device,
                                      local_vlm_path=str(args.vlm),local_files_only=True,precision="fp32_trainable")
        original.assert_eval_contract(runtime)
        json_write(args.out/"runtime-start.json",runtime.contract_metadata)
        summary=(run_eval(args,split,protocol,identity,runtime,original) if args.mode=="eval" else
                 run_signal(args,protocol,runtime))
        json_write(args.out/"runtime-final.json",runtime.contract_metadata)
        runtime.close()
        runtime=None
        json_write(args.out/"summary.json",summary)
        json_write(args.out/"status.json",{"state":"complete"})
    except BaseException as e:
        json_write(args.out/"status.json",{"state":"failed","detail":repr(e)})
        raise
    finally:
        if runtime is not None:
            runtime.close()


def read_eval(path, model, eval_split, seed, ids, frozen_models, protocol, selection_sha):
    cfg=load(path/"config.json")
    need(cfg["protocol_sha256"]==sha(PROTOCOL) and cfg["manifest_sha256"]==sha(MANIFEST) and
         cfg["split"]==eval_split and cfg["seed"]==seed and cfg["selection_sha256"]==selection_sha,"wrong run contract")
    need(load(path/"status.json")["state"]=="complete","evaluation incomplete")
    identity=cfg["identity"]["model_identity"]
    need(identity["model"]==model,"wrong model in run config")
    if frozen_models:
        need(identity==frozen_models[model],"wrong locked model")
    elif model in BASE_MODELS:
        need(identity["model_sha256"]==protocol["models"][model]["model_sha256"] and
             identity["metadata_sha256"]==protocol["models"][model]["metadata_sha256"],"wrong model assets")
    pool=load(path/"pool.json")
    summary=load(path/"summary.json")
    ep_file=path/"episodes.jsonl"
    need(sha(ep_file)==summary["episodes_sha256"],"episodes SHA changed")
    rows=[json.loads(line) for line in ep_file.read_text().splitlines()]
    need(len(rows)==len(ids)==summary["episodes"] and {r["init_state_id"] for r in rows}==set(ids)
         and sum(r["success"] for r in rows)==summary["successes"],"wrong episode count or IDs")
    for row in rows:
        j=row["init_state_id"]
        need((row["task_id"],row["model"],row["split"],row["evaluation_seed"])==(1,model,eval_split,seed)
             and row["policy_seed"]==seed+100000+j and row["reset_seed"]==seed+j
             and row["initial_state_sha256"]==pool["state_sha256"][j]
             and 1<=row["steps"]<=280 and len(row["noise_hashes"])==row["chunks"]==math.ceil(row["steps"]/50)
             and type(row["success"]) is bool,"wrong per-episode task, seed, state or length")
    return identity,{r["init_state_id"]:r for r in rows}


def paired(root, eval_split, models, split, protocol, frozen=None):
    identities, all_rows, batches={}, {}, []
    selection_sha=sha(root/"test-models.json") if eval_split=="test" else None
    for model,seed in itertools.product(models,protocol["seed_sets"][eval_split]):
        path=root/"eval"/eval_split/model/f"s{seed}"
        identity, rows=read_eval(path,model,eval_split,seed,split[eval_split],frozen,protocol,selection_sha)
        previous=identities.setdefault(model,identity)
        need(previous==identity,"model changed between seeds")
        all_rows[model,seed]=rows
        batches.append({"model":model,"seed":seed,"episodes":len(rows),"successes":sum(r["success"] for r in rows.values())})
    comparisons={}
    for other in models[1:]:
        cats=Counter()
        for seed,index in itertools.product(protocol["seed_sets"][eval_split],split[eval_split]):
            a=all_rows["SFT",seed][index]
            b=all_rows[other,seed][index]
            need(all(a[k]==b[k] for k in ("initial_state_sha256","observation_sha256","control_sha256","reset_seed","policy_seed")),
                 f"initial/control pairing failed: {other} {seed} / {index}")
            n=min(a["chunks"],b["chunks"])
            need(a["noise_hashes"][:n]==b["noise_hashes"][:n],f"noise pairing failed: {other} {seed} / {index}")
            cats[a["success"],b["success"]]+=1
        total=sum(cats.values())
        comparisons[other]={"both_success":cats[True,True],"sft_only":cats[True,False],
                            "candidate_only":cats[False,True],"both_fail":cats[False,False],
                            "episodes":total,"paired_delta_pp":100*(cats[False,True]-cats[True,False])/total}
    return {"split":eval_split,"scenes":len(split[eval_split]),"evaluation_seeds":protocol["seed_sets"][eval_split],
            "models":identities,"batches":batches,"versus_sft":comparisons}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    sub.add_parser("check-kit")
    for name in ("preflight","signal","eval"):
        cmd=sub.add_parser(name)
        for item in ("project","checkpoint","vlm"):
            cmd.add_argument("--"+item,required=True,type=lambda p:Path(p).resolve())
        cmd.add_argument("--model",required=True,choices=(*BASE_MODELS,TRAINED))
        if name!="preflight":
            cmd.add_argument("--out",required=True,type=Path)
            cmd.add_argument("--device",choices=("cuda","cpu"),default="cuda")
        if name=="eval":
            cmd.add_argument("--split",required=True,choices=("pilot","monitor","test"))
            cmd.add_argument("--seed",required=True,type=int)
            cmd.add_argument("--selection",type=Path)
    for name in ("pair","freeze-test"):
        cmd=sub.add_parser(name)
        cmd.add_argument("--root",required=True,type=Path)
        cmd.add_argument("--include-trained",action="store_true")
        if name=="pair":
            cmd.add_argument("--split",required=True,choices=("pilot","monitor","test"))
            cmd.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    split,protocol=contract()
    if args.mode=="check-kit":
        verify_assets(KIT/"assets",protocol)
        print("TASK1_KIT_OK: distinct 3/27/10/10 partitions, pinned assets")
    elif args.mode in {"preflight","signal","eval"}:
        identity=preflight(args.project,args.checkpoint,args.vlm,args.model,protocol)
        if args.mode=="preflight":
            print(json.dumps(identity,indent=2))
        else:
            run(args,split,protocol,identity)
    elif args.mode=="freeze-test":
        roster=(*BASE_MODELS,TRAINED) if args.include_trained else BASE_MODELS
        report=paired(args.root,"monitor",roster,split,protocol)
        selection={"task_id":1,"manifest_sha256":sha(MANIFEST),"protocol_sha256":sha(PROTOCOL),
                   "models":report["models"],"monitor_report":report}
        json_write(args.root/"test-models.json",selection,exclusive=True)
        print(f"TASK1_TEST_MODELS_FROZEN {list(roster)}")
    else:
        if args.split=="test":
            locked=load(args.root/"test-models.json")
            need(locked["protocol_sha256"]==sha(PROTOCOL) and locked["manifest_sha256"]==sha(MANIFEST),"invalid Test lock")
            roster=tuple(locked["models"])
            need(roster in (BASE_MODELS,(*BASE_MODELS,TRAINED)),"unexpected Test model set")
            report=paired(args.root,"test",roster,split,protocol,locked["models"])
        else:
            roster=(*BASE_MODELS,TRAINED) if args.include_trained else BASE_MODELS
            report=paired(args.root,args.split,roster,split,protocol)
        json_write(args.out,report,exclusive=True)
        print(f"TASK1_PAIRED_{args.split.upper()}_OK {list(roster)}")


if __name__=="__main__":
    main()
