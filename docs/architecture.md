# Architecture and source tour

```mermaid
flowchart TB
    Obs["Two RGB views + state8 + language"] --> Pre["Local processor / state pad32 / frozen prefix cache"]
    Pre --> Actor["SmolVLA action expert"]
    Actor --> Sample["SDE denoising + transition trace"]
    Sample --> Env["50-action chunk / 20 Hz control / LIBERO"]
    Env --> Group["Four same-start episodes and centered advantages"]
    Group --> Score["Current / old / fixed SFT reference log density"]
    Score --> Update["GRPO clip + optional reference KL + AdamW"]
    Update --> Actor
    Update --> Save["Checkpoint + RNG + optimizer + logical progress"]
    Env --> Ledger["Physical journal + budget"]
    Save --> Eval["Seeded ODE / frozen evaluation"]
```

| Stage | Tensor or invariant | Code |
| --- | --- | --- |
| Load policy and process observation | State `[B,8]` before model padding, 32-D model capacity. Task text and two batched RGB views condition the prefix. | [loader](../src/flowvla_rl/local_policy.py) · [runtime contract](../src/flowvla_rl/runtime_contract.py) |
| Generate actions | Up to 50 steps/chunk, padded action width inside the model and 7-D physical controls. SDE stores adjacent denoising states for re-scoring. | [SmolVLA sampling](../src/flowvla_rl/smolvla_sde.py) · [Gaussian kernel](../src/flowvla_rl/sde.py) |
| Reset and control | Group members share initial observation/control identity. Each uses its own policy seed. Simulator success returns a binary terminal reward. | [rollout](../src/flowvla_rl/libero_rollout.py) · [fixed partitions](../configs/task1-init-states.json) |
| Update | Group reward `[G,K]`, `K=4`; transition log-density arrays align denoising and valid action positions. Each episode has equal total weight. | [objective](../src/flowvla_rl/grpo.py) · [re-score and update](../src/flowvla_rl/training.py) · [reference](../src/flowvla_rl/reference.py) |
| Save and account | Publish a complete checkpoint after a group, compare path and identity at resume, maintain logical versus physical progress. | [checkpoint](../src/flowvla_rl/checkpointing.py) · [journal](../src/flowvla_rl/interaction_accounting.py) · [budget](../scripts/resource_budget.py) |
| Evaluate | ODE noise, frozen initial states, repeat evaluation seeds and paired outcomes. | [evaluator](../scripts/eval_local_policy.py) · [historical Task1 evaluator](../diagnostics/task1/task1_eval.py) |
| Diagnose | Three-step bounded action override and synchronized render/policy timing. | [grasp intervention](../diagnostics/grasp.py) · [profile wrapper](../scripts/profile_train.py) |

The exported package preserves the actual Task1 training code. Review the [source SHA inventory](../results/source-lock.json) for original and exported hashes. It records the few portable path changes.
