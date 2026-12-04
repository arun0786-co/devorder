"""accuracy and shape bias, with decisions restricted to the 7 mapped classes."""
import torch

from .data import MAPPED_IDX


def restricted_pred(logits: torch.Tensor, allowed=MAPPED_IDX) -> torch.Tensor:
    idx = torch.tensor(allowed, device=logits.device)
    return idx[logits[:, idx].argmax(dim=1)]


def shape_bias(pred: torch.Tensor, shape: torch.Tensor, texture: torch.Tensor) -> dict:
    """geirhos et al. 2019: shape hits / (shape hits + texture hits)."""
    s = int((pred == shape).sum())
    t = int((pred == texture).sum())
    n = int(pred.numel())
    return {"shape_bias": s / (s + t) if s + t else float("nan"),
            "shape_frac": s / n, "texture_frac": t / n, "n": n}
