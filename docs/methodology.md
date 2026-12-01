# Methodology

SmolVLA predicts a flow velocity field over a continuous action chunk. During training the stochastic sampler produces a trace of adjacent denoising states and emits an action chunk to the environment. The Gaussian transition density can be re-evaluated from this trace. The resulting objective uses conditional transition densities along sampled traces. The marginal density of an entire finished ODE action is outside this estimator.

With binary returns within a group, each advantage is the episode reward minus the group mean. Mixed rewards give nonzero centered advantages. Homogeneous groups consume logical and physical interaction budget and skip the update. On the same stored transitions, the learner forms the current-to-old likelihood ratio and clips the policy objective around 1. The fixed SFT reference supplies the k3 proxy from the reference-minus-current log density. Task0 KL sets its coefficient to 0.01. NoKL sets it to 0. [Advantage and loss](../src/flowvla_rl/grpo.py#L9) · [Learner re-scoring](../src/flowvla_rl/training.py#L111)

Actor gradients reach 153 named trainable tensors in the accepted precision regime. The trainable weights and density math use FP32 and forward can use BF16 autocast. The inner optimizer clips gradient norm at 1.0 independently of policy-ratio clipping. A ratio near 1 at the pre-update point validates trace compatibility and can still give nonzero gradients.

Discrete episode success is the training reward. Recorded robot contacts and target-object trajectories are interpretation aids for replay analysis. [Architecture and shape map](architecture.md)
