# Methodology

SmolVLA predicts a flow velocity field over a continuous action chunk. During training the stochastic sampler produces a trace of adjacent denoising states and emits an action chunk to the environment. The Gaussian transition density can be re-evaluated from this trace. The resulting objective uses conditional transition densities along sampled traces. The marginal density of an entire finished ODE action is outside this estimator.

With binary returns within a group, the advantage for episode (i) is (A_i=r_i-mathrm{mean}(r)). Mixing successes and failures gives nonzero centered advantages. Homogeneous groups still count against the interaction and logical group budgets. The update evaluates the ratio of current to rollout transition probabilities and clips around 1. The fixed SFT reference supplies a k3 proxy with difference (log p_mathrm{ref}-log p_	heta). KL coefficient 0.01 and 0 define the two Task0 arms. [GRPO](../src/flowvla_rl/grpo.py) · [Training](../src/flowvla_rl/training.py)

Actor gradients reach 153 named trainable tensors in the accepted precision regime. The trainable weights and density math use FP32 and forward can use BF16 autocast. The inner optimizer clips gradient norm at 1.0 independently of policy-ratio clipping. A ratio near 1 at the pre-update point validates trace compatibility and can still give nonzero gradients.

Discrete episode success is the training reward. Recorded robot contacts and target-object trajectories are interpretation aids for replay analysis. [Architecture and shape map](architecture.md)
