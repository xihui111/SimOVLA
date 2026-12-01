from types import SimpleNamespace

import pytest

from flowvla_rl.training import episode_balanced_chunk_weights


def test_episode_balanced_chunk_weights_do_not_favor_long_episodes() -> None:
    chunks = [
        SimpleNamespace(episode_id=0),
        SimpleNamespace(episode_id=0),
        SimpleNamespace(episode_id=0),
        SimpleNamespace(episode_id=1),
    ]
    weights = episode_balanced_chunk_weights(chunks)
    assert weights[:3] == pytest.approx([1 / 6, 1 / 6, 1 / 6])
    assert weights[3] == pytest.approx(1 / 2)
    assert sum(weights) == pytest.approx(1.0)


def test_initial_ratio_guard_rejects_cancellation_and_nonfinite():
    import torch
    import pytest
    from flowvla_rl.training import check_initial_ratio

    old = torch.zeros(1, 2)
    result = check_initial_ratio(old.clone(), old)
    assert result["ratio_max_abs_deviation"] == 0.0
    # Mean ratio is exactly one, but neither transition matches the old policy.
    cancelled = torch.tensor([[0.9, 1.1]]).log()
    with pytest.raises(RuntimeError, match="maximum per-transition"):
        check_initial_ratio(cancelled, old)
    with pytest.raises(RuntimeError, match="nonfinite"):
        check_initial_ratio(torch.tensor([[float("nan"), 0.0]]), old)
