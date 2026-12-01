# Reproduction guide

## CPU checks

Use Python 3.12+ for the package. Run the result check first. It uses only the standard library and neither downloads models nor creates job output.

```bash
python scripts/verify_results.py
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
PYTHONPATH="$PWD/src:$PWD/scripts" python -m pytest -q
python scripts/demo_grpo_signal.py
python scripts/train_grpo_libero.py --help
python scripts/eval_local_policy.py --help
```

The install command selects a CPU-only PyTorch wheel. Use a Linux or WSL shell for the listed tests. The budget integration checks also import the CLI wrappers in subprocesses. The CPU tests use small tensors and synthetic fixtures. The smoke exercises the project's group advantage, ratio and gradient computation. Model and simulator prerequisites follow below. [CPU workflow](../.github/workflows/cpu.yml)

## Real-model prerequisites and assets

The historical environment used Linux, Python 3.12, PyTorch 2.11.0+cu128, torchvision 0.26.0+cu128, LeRobot v0.6.0 at commit `30da8e687a6dfc617fcd94afc367ac7071c376ce`, hf-libero 0.1.4, MuJoCo 3.8.1, robosuite 1.4.0 and OSMesa. Install compatible Linux system libraries and follow the pinned LeRobot setup. Verify OS/renderer support before model execution. [LeRobot v0.6.0](https://github.com/huggingface/lerobot/tree/v0.6.0) · [Official LIBERO guide](https://huggingface.co/docs/lerobot/main/libero)

Use local asset directories available on your machine.

| Asset | Fixed source and verification |
| --- | --- |
| SFT | [sft-100pct-baseline at a120aa9](https://huggingface.co/MorpheusTzz/smolvla-grpo-libero-object/tree/a120aa9b51f8e55db5ad8284e051963c61a2f5ed/sft-100pct-baseline), model SHA256 `d5371dfe44e72a8b247e32dd0ae4b6f8129daf54446d897c78c62d7e487c4e40` |
| VLM configuration/tokenizer | [SmolVLM2-500M at 7b375e1](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/7b375e1b73b11138ff12fe22c8f2822d8fe03467) |
| Simulator | [LIBERO asset snapshot at 0b3ea86](https://huggingface.co/datasets/lerobot/libero-assets/tree/0b3ea86be5fe169d0fd036ae63d1070ec09e90f6), configured with the matching BDDL and initial states |

Keep the SFT `config.json`, pre/postprocessor configs and normalizer tensors beside its weight. Set `SFT` and `VLM` to the respective directories. The local LIBERO configuration must point to your own installed assets.

## Example entrypoints requiring the assets

Run from the repository root in Bash. These invocations illustrate the model interface and a bounded sampling group, using fresh output directories. They are separate from the historical formal contracts.

```bash
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa OMP_NUM_THREADS=4
python scripts/capture_libero_observation.py --task-id 1 --init-state-id 3 --output outputs/observation
python scripts/infer_smolvla_once.py --device cuda --checkpoint "$SFT" --vlm-config "$VLM" --observation outputs/observation/policy-observation.pt --output outputs/inference
python scripts/train_grpo_libero.py --checkpoint "$SFT" --reference-checkpoint "$SFT" --vlm-config "$VLM" --local-files-only --task-ids 1 --init-state-manifest configs/task1-init-states.json --seed 17 --sampling-groups 1 --max-attempts 1 --run-root outputs/smoke-train
python scripts/eval_local_policy.py --checkpoint "$SFT" --vlm-config "$VLM" --init-state-manifest configs/task1-init-states.json --split monitor --seed 43117 --out outputs/sft-monitor
```

A sampled homogeneous group can complete with zero optimizer updates. The original training entry writes config, reward and update logs, a publish marker, and a checkpoint at a complete group boundary. `scripts/cloud_job.py` wraps process and budget accounting. Review its help and set limits before paid runs. `scripts/summarize_interactions.py` reads the physical journal.

The historical Task1 evaluator and grasp replay in `diagnostics/` are preserved for source review. Exact historical invocation additionally needs the original evaluator protocol, simulator identities, model checkpoints, case manifests and action arrays, which were retained internally. The exported `eval_local_policy.py` can run a fresh ODE evaluation with supplied assets. Using it with the example arguments does not recreate the full B6 or Task1 publication matrix. `scripts/profile_train.py` wraps the trainer with trace capture. CPU checks and `--help` validate the export without invoking a new simulator or CUDA job.
