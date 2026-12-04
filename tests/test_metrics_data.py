import torch

from devorder.data import GEIRHOS_TO_CIFAR, MAPPED_IDX, parse_cue_conflict
from devorder.metrics import restricted_pred, shape_bias


def test_parse():
    assert parse_cue_conflict("airplane1-bicycle2.png") == ("airplane", "bicycle")
    assert parse_cue_conflict("car10-truck3.png") == ("car", "truck")


def test_mapping():
    assert len(GEIRHOS_TO_CIFAR) == 7 and MAPPED_IDX == (0, 1, 2, 3, 5, 8, 9)


def test_restricted_pred_ignores_unmapped():
    logits = torch.zeros(1, 10)
    logits[0, 4] = 10.0  # deer, unmapped
    logits[0, 8] = 1.0
    assert restricted_pred(logits).item() == 8


def test_shape_bias():
    pred = torch.tensor([0, 0, 1, 2])
    sh = torch.tensor([0, 0, 3, 3])
    tx = torch.tensor([1, 1, 1, 5])
    r = shape_bias(pred, sh, tx)
    assert r["shape_bias"] == 2 / 3 and r["n"] == 4
