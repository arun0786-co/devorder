import torch

from devorder.model import SmallResNet
from devorder.train import augment, train_run


def test_model_shape():
    assert SmallResNet()(torch.rand(2, 3, 32, 32)).shape == (2, 10)


def test_augment_keeps_shape_and_content():
    x = torch.rand(5, 3, 32, 32)
    y = augment(x, torch.Generator().manual_seed(0))
    assert y.shape == x.shape
    assert abs(y.mean() - x.mean()) < 0.05


def test_tiny_run_cpu():
    g = torch.Generator().manual_seed(0)
    xtr = torch.randint(0, 256, (128, 3, 32, 32), generator=g, dtype=torch.uint8)
    ytr = torch.randint(0, 10, (128,), generator=g)
    test = (xtr[:32], ytr[:32])
    sh = torch.tensor([0, 1, 2, 3])
    probes = {"cue_conflict": (xtr[:4], sh, torch.tensor([1, 2, 3, 5]), ["a"] * 4)}
    out = train_run("shuffled", 0, (xtr, ytr), test, probes, "cpu", e1=1, e2=1, bs=32, log=lambda s: None)
    assert [h["phase"] for h in out["history"]] == [1, 2]
    assert 0 <= out["history"][-1]["acc_clean"] <= 1
