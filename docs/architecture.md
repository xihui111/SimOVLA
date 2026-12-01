# Architecture and source tour

```mermaid
flowchart TB
    Obs["Two RGB views + state8 + language"] --> Pre["Processor / state pad32 / frozen prefix cache"]
    Pre --> Actor["SmolVLA action expert"]
    Actor --> Sample["SDE denoising + stored old transition densities"]
    Sample --> Env["Action chunk / 20 Hz control / LIBERO"]
    Env --> Group["Four same-start episodes and centered advantages"]
    Group --> Score["Current and fixed-SFT re-scoring of stored transitions"]
    Score --> Update["GRPO clip + optional reference KL + AdamW"]
    Update --> Actor
    Update --> Save["Checkpoint + RNG + optimizer + logical progress"]
    Env --> Ledger["Physical journal + budget"]
    Save --> Eval["Seeded ODE / frozen evaluation"]
```

## Tensor shapes and data flow

These shapes describe the recorded SFT configuration and the **single-environment** runtime. The model's chunk size and execution horizon are 50, its padded action and state widths are 32, and its SDE sampler uses 10 denoising steps. They are different axes, not 50 denoising steps. `H` and `W` below are the environment's configured image height and width.

| Stage | Shape or invariant | Source |
| --- | --- | --- |
| Environment-processed input | Two RGB float32 tensors each `[1, 3, H, W]` in `[0,1]`, state `[1, 8]` and a one-element task-text list. The model pads state to width 32. | [Input contract](../src/flowvla_rl/runtime_contract.py) · [prefix preparation](../src/flowvla_rl/smolvla_sde.py) |
| SDE action chunk | Initial noise `[1, 50, 32]`; stored states `[1, 11, 50, 32]` and per-element old transition log densities `[1, 10, 50, 32]`. Ten transitions connect eleven states. | [`sample_sde_chunk`](../src/flowvla_rl/smolvla_sde.py) |
| Executed actions | Slice the padded chunk to seven action dimensions, then postprocess to `[1, 50, 7]`. Each environment step consumes `[1, 7]`; early termination can leave positions unexecuted. | [`collect_episode`](../src/flowvla_rl/libero_rollout.py) |
| Mask and rewards | `valid_positions` is `[1, 50]`; padded action dimensions and unexecuted positions are masked. A four-episode group has rewards `[1, 4]` and centered advantages `[1, 4]`. | [sampler masks](../src/flowvla_rl/smolvla_sde.py) · [`collect_group`](../src/flowvla_rl/libero_rollout.py) |
| Re-score and update | Per chunk, stored old and re-scored current/reference log densities each have shape `[1, 10]`; `optimize_grpo` passes `[1, 1, 10]` to `grpo_loss` with one episode advantage. It accumulates episode-balanced chunk gradients before the optimizer step. | [`optimize_grpo`](../src/flowvla_rl/training.py) · [`grpo_loss`](../src/flowvla_rl/grpo.py) |
| Seeded ODE evaluation | Evaluation draws noise `[1, 50, 32]` and checks normalized and postprocessed actions `[1, 50, 7]`. No optimizer is created. | [`collect_ode_episode`](../scripts/eval_local_policy.py) |

The original checkpoint's state feature declaration and the actual environment state differ; the runtime validates the actual eight values and their statistics before padding. It does not discard two values. See [reproducibility](reproducibility.md) for the fixed asset identity.

## Training and evaluation calls

1. [`train_grpo_libero.main`](../scripts/train_grpo_libero.py) creates the runtime, fixed original-SFT reference and AdamW optimizer, then calls `collect_group`.
2. [`collect_group` and `collect_episode`](../src/flowvla_rl/libero_rollout.py) restore the group start, sample a policy chunk, execute it, record valid positions and center terminal rewards. A homogeneous group consumes interactions and skips the update.
3. [`sample_sde_chunk`](../src/flowvla_rl/smolvla_sde.py) records detached sampled states and old-policy conditional transition log densities. They are not the exact marginal probability of a completed ODE action.
4. [`optimize_grpo`](../src/flowvla_rl/training.py) re-scores the same states under current and fixed-reference experts, checks the initial ratio, calls [`grpo_loss`](../src/flowvla_rl/grpo.py), accumulates weighted gradients, clips gradient norm and steps AdamW. The original SFT reference remains fixed.
5. [`save_training_checkpoint` and `restore_training_state`](../src/flowvla_rl/checkpointing.py) handle weights, optimizer, RNG and progress at the stated boundary. [`collect_ode_episode`](../scripts/eval_local_policy.py) uses seeded ODE inference for evaluation; it does not train.

For a short source tour, follow [training main](../scripts/train_grpo_libero.py#L186), [policy loader](../src/flowvla_rl/local_policy.py#L91), [group rollout](../src/flowvla_rl/libero_rollout.py#L624), [SDE sampler](../src/flowvla_rl/smolvla_sde.py#L164), [GRPO objective](../src/flowvla_rl/grpo.py#L38), [learner](../src/flowvla_rl/training.py#L111), [save and restore](../src/flowvla_rl/checkpointing.py#L220), and [ODE evaluator](../scripts/eval_local_policy.py#L64). [Interaction accounting](../src/flowvla_rl/interaction_accounting.py) and [source SHA inventory](../results/source-lock.json) provide additional audit context.

## Five-minute CPU walkthrough

After Python 3.12+ and the [CPU-only setup](reproducibility.md#cpu-checks), run from the repository root:

```bash
python scripts/verify_results.py
python -m pytest -q tests/test_core_grpo.py tests/test_core_sde.py
python scripts/demo_grpo_signal.py
python scripts/train_grpo_libero.py --help
```

The first command recomputes published tables from exported rows. The tests use small synthetic tensors. The demo calls the real group-advantage and GRPO loss functions with a **scalar Bernoulli policy**: compare the mixed-reward nonzero gradient with the two all-equal reward groups' zero gradients. The ratio is one before the update in all three cases. This is a numerical teaching example, not a SmolVLA or LIBERO rollout. Initial dependency download is separate from the walkthrough time.
