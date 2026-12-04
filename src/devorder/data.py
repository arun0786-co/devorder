"""cifar-10 tensors and the geirhos shape probes mapped onto cifar-10 classes."""
import re
from pathlib import Path

import numpy as np
import torch

CIFAR_CLASSES = ("airplane", "automobile", "bird", "cat", "deer",
                 "dog", "frog", "horse", "ship", "truck")

# geirhos 16-class name -> cifar-10 index. 7 of the 16 categories have a
# cifar-10 counterpart; the other 9 (bear, bicycle, bottle, chair, clock,
# elephant, keyboard, knife, oven) do not and are not used.
GEIRHOS_TO_CIFAR = {"airplane": 0, "car": 1, "bird": 2, "cat": 3,
                    "dog": 5, "boat": 8, "truck": 9}
MAPPED_IDX = tuple(sorted(GEIRHOS_TO_CIFAR.values()))

MEAN = torch.tensor([0.4914, 0.4822, 0.4465])
STD = torch.tensor([0.2470, 0.2435, 0.2616])


def load_cifar(root: str | Path):
    from torchvision.datasets import CIFAR10
    tr = CIFAR10(str(root), train=True, download=False)
    te = CIFAR10(str(root), train=False, download=False)
    f = lambda d: torch.from_numpy(np.asarray(d.data)).permute(0, 3, 1, 2).contiguous()
    return (f(tr), torch.tensor(tr.targets)), (f(te), torch.tensor(te.targets))


def parse_cue_conflict(name: str):
    """'airplane1-bicycle2.png' -> ('airplane', 'bicycle')."""
    stem = Path(name).stem
    shape, texture = stem.split("-")
    strip = lambda s: re.sub(r"\d+$", "", s)
    return strip(shape), strip(texture)


def _load_png(path: Path, size: int) -> torch.Tensor:
    from PIL import Image
    im = Image.open(path).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    return torch.from_numpy(np.asarray(im)).permute(2, 0, 1).contiguous()


def load_cue_conflict(root: str | Path, size: int = 32):
    """images whose shape and texture classes are both mapped and differ.

    returns uint8 images (n, 3, size, size), shape labels, texture labels
    (both as cifar-10 indices) and file names.
    """
    root = Path(root) / "style-transfer-preprocessed-512"
    imgs, sh, tx, names = [], [], [], []
    for p in sorted(root.glob("*/*.png")):
        s, t = parse_cue_conflict(p.name)
        if s == t or s not in GEIRHOS_TO_CIFAR or t not in GEIRHOS_TO_CIFAR:
            continue
        imgs.append(_load_png(p, size))
        sh.append(GEIRHOS_TO_CIFAR[s])
        tx.append(GEIRHOS_TO_CIFAR[t])
        names.append(p.name)
    if not imgs:
        raise FileNotFoundError(f"no cue-conflict images under {root}")
    return torch.stack(imgs), torch.tensor(sh), torch.tensor(tx), names


def load_shape_only(root: str | Path, kind: str, size: int = 32):
    """'filled-silhouettes' or 'edges': 10 images per class, label from folder."""
    root = Path(root) / kind
    imgs, ys = [], []
    for c, idx in sorted(GEIRHOS_TO_CIFAR.items()):
        for p in sorted((root / c).glob("*.png")):
            imgs.append(_load_png(p, size))
            ys.append(idx)
    if not imgs:
        raise FileNotFoundError(f"no {kind} images under {root}")
    return torch.stack(imgs), torch.tensor(ys)
