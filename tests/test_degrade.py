import torch

from devorder.degrade import blur, degrade, gray, params_from_level


def imgs(b=4, seed=0):
    return torch.rand(b, 3, 32, 32, generator=torch.Generator().manual_seed(seed))


def test_clean_level_is_identity():
    x = imgs()
    assert torch.allclose(degrade(x, torch.ones(4)), x, atol=1e-6)


def test_newborn_level_is_gray_low_contrast_blurred():
    x = imgs()
    y = degrade(x, torch.zeros(4))
    # grayscale: channels equal
    assert torch.allclose(y[:, 0], y[:, 1], atol=1e-5) and torch.allclose(y[:, 1], y[:, 2], atol=1e-5)
    assert y.std() < 0.2 * gray(x).std()


def test_blur_keeps_mean_and_lowers_variance():
    x = imgs()
    y = blur(x, torch.full((4,), 1.5))
    assert abs(y.mean().item() - x.mean().item()) < 1e-2
    assert y.var() < 0.5 * x.var()


def test_blur_is_per_image():
    x = imgs(2)
    y = blur(x, torch.tensor([1e-4, 2.0]))
    assert torch.allclose(y[0], x[0], atol=1e-4)
    assert not torch.allclose(y[1], x[1], atol=1e-2)


def test_params_monotone():
    p = torch.linspace(0, 1, 11)
    s, c, sat = params_from_level(p)
    assert (s.diff() <= 0).all() and (c.diff() >= 0).all() and (sat.diff() >= 0).all()
    assert s[-1] == 0 and c[-1] == 1 and sat[-1] == 1
