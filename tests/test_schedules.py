import pytest
import torch

from devorder.schedules import SCHEDULES, levels


def dose(schedule, steps=2000, n=64):
    g = torch.Generator().manual_seed(0)
    return torch.cat([levels(schedule, s / steps, n, g) for s in range(steps)])


def test_shuffled_matches_developmental_marginal():
    dev, shf, rev = dose("developmental"), dose("shuffled"), dose("reversed")
    qs = torch.linspace(0.05, 0.95, 19)
    assert torch.allclose(dev.quantile(qs), shf.quantile(qs), atol=0.02)
    assert torch.allclose(dev.quantile(qs), rev.quantile(qs), atol=0.02)
    assert abs(dev.mean() - shf.mean()) < 0.01


def test_order():
    assert levels("developmental", 0.0, 3).eq(0).all()
    assert levels("developmental", 0.9, 3).allclose(torch.full((3,), 0.9))
    assert levels("reversed", 0.0, 3).eq(1).all()
    assert levels("clean", 0.3, 3).eq(1).all()


def test_late_only():
    assert levels("late_only", 0.5, 3).eq(1).all()
    assert levels("late_only", 0.75, 3).eq(0).all()
    d = dose("late_only")
    assert abs((1 - d).mean() - 0.125) < 0.01  # quarter of the developmental dose of 0.5


def test_bad_inputs():
    with pytest.raises(ValueError):
        levels("nope", 0.1, 2)
    with pytest.raises(ValueError):
        levels("clean", 1.5, 2)
    assert set(SCHEDULES) == {"developmental", "reversed", "shuffled", "clean", "late_only"}
