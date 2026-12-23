# SimOVLA

[![CPU checks](https://github.com/xihui111/SimOVLA/actions/workflows/cpu.yml/badge.svg?branch=main)](https://github.com/xihui111/SimOVLA/actions/workflows/cpu.yml)

Online reinforcement-learning post-training for **SmolVLA** in **LIBERO Object**. This project adapts the community FlowVLA-RL implementation to audit continuous action sampling, compare policies on matched scenes, and recover a training run at a complete-group boundary. The vision-language backbone stays frozen. RL updates the model's action expert and associated projections.

[简体中文](README_zh.md) · [Reproduce the tables](docs/reproducibility.md) · [Source tour](docs/architecture.md) · [Experimental protocol](docs/experiments.md)

## Results

**[Adaptive action execution · 700 episodes](adaptive/)** — With one frozen Task0 RL checkpoint, replanning after 8 or 16 steps with feedback reached **90%** versus **70%** for the original 50-step prefix in a two-seed replication. Fixed 8 reached 91% and fixed 9 reached 94%. The adaptive scheduler used **11% fewer model calls than fixed 8**. Feedback alone added no successes in the replication. [Code](adaptive/guard.py) · [Paired comparisons](adaptive/contrasts.csv) · [Report in Chinese](adaptive/report_zh.pdf)

**Task0 B6 evaluates seven policies over 3,500 matched rollout episodes.** On the separate Task1 fixed Test, three independent training seeds reached **65%, 65% and 70%**, up **26.67 percentage points on average** from the 40% SFT baseline.

| Protocol and model | SFT | KL | NoKL |
| --- | ---: | ---: | ---: |
| Task0 B6 · S17 | 44.0% | 66.4% | 69.4% |
| Task0 B6 · S29 | 44.0% | 72.0% | 76.6% |
| Task0 B6 · S43 | 44.0% | 66.2% | 68.4% |

B6 uses 50 fixed new initial states × 10 evaluation seeds per model. The same 220/500 SFT episodes are referenced in all three rows. KL/NoKL match within-seed logical group opportunities. Actual interaction counts vary. NoKL leads by +3.0, +4.6 and +2.2 percentage points in this evaluation. These are descriptive comparisons of three trained seed pairs under this fixed protocol.

| Task1 model | Monitor | Test |
| --- | ---: | ---: |
| Original SFT | 11/20 | 8/20 |
| Task0 KL-S29 | 12/20 | 11/20 |
| Task1-S17 | 12/20 | 13/20 |
| Task1-S29 | 15/20 | 13/20 |
| Task1-S43 | 16/20 | 14/20 |

Task1 Test uses 10 frozen initial states × two evaluation seeds per model. The three training seeds reach **66.67% mean, 2.89 pp sample SD**. The gains against SFT are +25/+25/+30 pp, or **+26.67 pp on average**. Against Task0 KL-S29, each policy also loses three previously successful pairs. [Per-scene results, training curves and full pairing](docs/experiments.md)

## Failure analysis and profiling

- **Suppress-Z.** Four strict historical baselines matched the original actions byte for byte. A three-step override changed only 12 positive vertical command components across four cases. Both arms succeeded on 2/4 and peak lift fell in all four cases. Contact timing localizes behavior in those cases; contact logs do not measure grasp force.
- **OMP4 vs OMP2.** The ABBA comparison measured 29.155 vs 29.370 groups/h after one warmup group. The complete trainer totals were 1,206.35 vs 1,217.86 s. Behavior checks passed, throughput improved by 0.74% and trainer time grew. The acceptance rule required at least 20% higher throughput and no end-to-end slowdown, so the project kept OMP4. In the separate synchronized profile, OSMesa render accounted for 86.80% of post-warmup environment-step time. [Timing details and figures](docs/experiments.md)

## Demo

![Recorded end-effector and target-object trajectories from matched LIBERO rollouts](assets/demo/paired-trajectory.png)

These curves come from the real D38 simulation replays. On **new-000 / evaluation seed 45117**, Task0 KL-S29 succeeds at step 137 and SFT reaches the 280-step limit. On **new-019 / 53117**, both policies fail. Both pairs were selected for diagnosis. The formal success rates come from the full B6 matrix.

## Highlights

- **Online VLA updates.** Same-state SDE rollouts share a frozen VLM KV prefix cache across 10 denoising steps, masking padded dimensions and unexecuted post-termination steps. The trainer re-scores stored transitions under a Dr.GRPO objective with optional $k_3$ reference KL and episode-balanced single-chunk gradient accumulation.
- **Rollout–learner precision alignment.** Unifying the `bfloat16` forward autocast path with `float32` trainable weights and density math eliminates silent importance-ratio collapse (where `bf16` rollout vs `fp32` rescoring drifted by $\Delta\log p = -1.07$, or $\text{ratio} = 0.34$, stalling 75 updates); `check_initial_ratio` enforces exact `ratio == 1.0` ($\Delta\log p = 0$) before every optimizer step. [Sampler contract](src/flowvla_rl/smolvla_sde.py) · [Learner audit](src/flowvla_rl/training.py)
- **Matched comparison and KL ablation.** Task0 B6 covers 3,500 paired rollout episodes (SFT 44.0% → best 76.6%, with NoKL leading matched-budget KL by +2.2 to +4.6 pp across all three seeds). Task1 complements S17 with S29 and S43 from the same SFT (+26.67 pp mean gain on fixed Test).
- **Bottleneck profiling and parallel rollout.** Synchronized profiling localized 91.9% of single-env rollout time to CPU reset and simulation (OSMesa render alone takes 86.80% of step time, while GPU inference takes 7.8%). [`libero_rollout_parallel.py`](src/flowvla_rl/libero_rollout_parallel.py) adds an `AsyncVectorEnv` reset-matched group collector that asserts identical initial observation digests across workers and batches policy inference.
- **Recovery and accounting.** Checkpoints track AdamW, RNG and logical progress. The interaction journal tracks actual requests and confirmed steps. One historical Task1-S17 CUDA recovery matched the original endpoint tensors, optimizer and RNG.
- **Engineering decisions with controls.** A bounded grasp intervention yielded a negative result. An ABBA thread comparison preserved recorded behavior and failed the +20% throughput adoption gate.

## Architecture and method

```mermaid
flowchart LR
    A["RGB views + state8 + language"] --> B["Processor + frozen VLM prefix"]
    B --> C["SmolVLA action expert"]
    C --> D["SDE action chunk"]
    D --> E["LIBERO closed loop"]
    E --> F["Same-start group of four episodes"]
    F --> G["Centered rewards + stored transition log density"]
    G --> H["Re-score current + fixed SFT reference"]
    H --> I["Clipped GRPO + optional KL"]
    I --> J["FP32 gradients / AdamW"]
    J --> C
    J --> K["Checkpoint + budget + interaction journal"]
    K --> L["Fixed-seed ODE evaluation"]
```

The policy predicts chunks of 7-D continuous controls. Training uses SDE denoising and the sampled transition density as a surrogate. Evaluation uses seeded ODE denoising. Per-episode advantage is terminal reward minus its group mean. Homogeneous reward groups consume the sampling budget and skip optimization. [Tensor shapes and source map](docs/architecture.md) · [Objective and numerical checks](docs/methodology.md)

## Reproducibility

```bash
python scripts/verify_results.py
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[test]"
PYTHONPATH="$PWD/src:$PWD/scripts" python -m pytest -q
python scripts/demo_grpo_signal.py
```

The first command uses only the standard library and checks exported rows against accepted results. The tensor smoke uses the actual loss with a scalar Bernoulli policy. For real SmolVLA inference, rollouts, training, asset revision checks and optional historical diagnostics, follow the [reproduction guide](docs/reproducibility.md).

| Directory | Contents |
| --- | --- |
| [src/flowvla_rl](src/flowvla_rl) | Model loading, SDE, GRPO, closed-loop and parallel rollout, checkpoint and trace accounting |
| [scripts](scripts) · [configs](configs) | Training, ODE evaluation, budget wrapper, profiling and result checks |
| [diagnostics](diagnostics) | Archived intervention and fixed Task1 evaluator source, with documented research inputs |
| [tests](tests) | Selected existing CPU tests |
| [results](results) · [assets](assets) | Reviewable result rows, source fingerprints and plots |

## Limitations and attribution

The experiments are in simulation on two LIBERO Object tasks. Exact SFT coverage of the evaluation scenes remains unknown. The independent CUDA result applies to one S17 recovery boundary. Historical full SDE trajectories are unavailable for that comparison. [Evidence boundaries](docs/limitations.md)

Built on [FlowVLA-RL](https://github.com/BlackMirean/FlowVLA-RL), [SmolVLA](https://arxiv.org/abs/2506.01844), [LeRobot](https://github.com/huggingface/lerobot) and [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO). SimOVLA contributions concern experimental controls, precision and recovery engineering, diagnostics, and analysis. [Attribution and license scope](NOTICE.md)
