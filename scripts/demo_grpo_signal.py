# Teaching demo using the project's real GRPO loss; this is NOT a VLA rollout.
import torch
from flowvla_rl.grpo import compute_group_advantages, grpo_loss

actions = torch.tensor([1.0, 0.0, 0.0, 1.0])
for label, reward_values in [
    ("mixed", [1.0, 0.0, 0.0, 1.0]),
    ("all_fail", [0.0, 0.0, 0.0, 0.0]),
    ("all_success", [1.0, 1.0, 1.0, 1.0]),
]:
    rewards = torch.tensor([reward_values])  # [groups=1, group_size=4]
    advantages = compute_group_advantages(rewards)[0]
    theta = torch.nn.Parameter(torch.tensor(0.0))
    optimizer = torch.optim.SGD([theta], lr=0.1)
    logp = torch.distributions.Bernoulli(logits=theta).log_prob(actions).reshape(4, 1, 1)
    old_logp = logp.detach().clone()
    ref_logp = old_logp.clone()
    loss, metrics = grpo_loss(logp, old_logp, ref_logp, advantages,
                              clip_epsilon=0.2, kl_beta=0.01)
    optimizer.zero_grad()
    loss.backward()
    gradient = theta.grad.item()
    optimizer.step()
    probability = torch.sigmoid(theta.detach()).item()
    assert abs(metrics["ratio_mean"].item() - 1.0) < 1e-6
    if label == "mixed":
        assert gradient < 0 and probability > 0.5
    else:
        assert gradient == 0.0 and probability == 0.5
    print(f"{label}: rewards={reward_values}, advantages={advantages.tolist()}")
    print(f"  loss={loss.item():.6f}, ratio={metrics['ratio_mean'].item():.3f}, "
          f"grad={gradient:.6f}, theta={theta.item():.6f}, p(action=1)={probability:.8f}")
