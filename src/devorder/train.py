"""two-phase training: phase 1 follows a schedule, phase 2 is clean continuation."""
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from . import data as D
from .degrade import blur, contrast, degrade, saturate
from .metrics import restricted_pred, shape_bias
from .model import SmallResNet
from .schedules import levels


def normalize(x):
    return (x - D.MEAN.to(x.device)[None, :, None, None]) / D.STD.to(x.device)[None, :, None, None]


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """random crop (pad 4, reflect) and horizontal flip, batched. x float (b, c, 32, 32)."""
    b, c, h, w = x.shape
    xp = F.pad(x, (4, 4, 4, 4), mode="reflect")
    oy = torch.randint(0, 9, (b,), generator=gen).to(x.device)
    ox = torch.randint(0, 9, (b,), generator=gen).to(x.device)
    ar = torch.arange(h, device=x.device)
    rows = (oy[:, None] + ar[None, :])  # (b, h)
    cols = (ox[:, None] + ar[None, :])
    bi = torch.arange(b, device=x.device)[:, None, None]
    out = xp.permute(0, 2, 3, 1)[bi, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    flip = (torch.rand(b, generator=gen) < 0.5).to(x.device)
    out = torch.where(flip[:, None, None, None], out.flip(3), out)
    return out.contiguous()


EVAL_CORRUPTIONS = {
    "clean": lambda x: x,
    "blur1": lambda x: blur(x, torch.full((x.shape[0],), 1.0, device=x.device)),
    "blur2": lambda x: blur(x, torch.full((x.shape[0],), 2.0, device=x.device)),
    "contrast03": lambda x: contrast(x, torch.full((x.shape[0],), 0.3, device=x.device)),
    "gray": lambda x: saturate(x, torch.zeros(x.shape[0], device=x.device)),
    # not part of any training diet: an out-of-diet check
    "noise01": lambda x: (x + 0.1 * torch.randn(x.shape, generator=torch.Generator().manual_seed(0)).to(x.device)).clamp(0, 1),
}


@torch.no_grad()
def predict(model, x_u8: torch.Tensor, device, fn=lambda x: x, bs=1000):
    model.eval()
    out = []
    for i in range(0, len(x_u8), bs):
        x = x_u8[i:i + bs].to(device).float() / 255.0
        out.append(model(normalize(fn(x))).float().cpu())
    return torch.cat(out)


def evaluate(model, device, test, probes) -> dict:
    xt, yt = test
    res = {}
    for name, fn in EVAL_CORRUPTIONS.items():
        res[f"acc_{name}"] = (predict(model, xt, device, fn).argmax(1) == yt).float().mean().item()
    xc, sh, tx, _ = probes["cue_conflict"]
    pred = restricted_pred(predict(model, xc, device))
    res.update({f"cc_{k}": v for k, v in shape_bias(pred, sh, tx).items()})
    for kind in ("filled-silhouettes", "edges"):
        if kind in probes:
            xs, ys = probes[kind]
            res[f"acc7_{kind}"] = (restricted_pred(predict(model, xs, device)) == ys).float().mean().item()
    return res


def cosine_lr(opt, base, step, total):
    lr = 0.5 * base * (1 + math.cos(math.pi * step / total))
    for g in opt.param_groups:
        g["lr"] = lr


def train_run(schedule: str, seed: int, train, test, probes, device, e1: int, e2: int,
              bs: int = 256, lr1: float = 0.1, lr2: float = 0.05, wd: float = 5e-4,
              eval_every2: int | None = None, log=print) -> dict:
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = SmallResNet().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=lr1, momentum=0.9, weight_decay=wd, nesterov=True)
    xtr, ytr = train
    n = len(xtr)
    steps_per_epoch = n // bs
    hist = []
    t0 = time.time()

    def epoch(phase, ep, total_eps, base_lr):
        model.train()
        perm = torch.randperm(n, generator=gen)
        tot_loss = 0.0
        for k in range(steps_per_epoch):
            step = ep * steps_per_epoch + k
            cosine_lr(opt, base_lr, step, total_eps * steps_per_epoch)
            idx = perm[k * bs:(k + 1) * bs]
            x = xtr[idx].to(device).float() / 255.0
            y = ytr[idx].to(device)
            x = augment(x, gen)
            if phase == 1:
                t = step / (total_eps * steps_per_epoch)
                p = levels(schedule, t, len(idx), gen, device=device)
                x = degrade(x, p)
            loss = F.cross_entropy(model(normalize(x)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot_loss += loss.item() if k % 20 == 0 else 0.0
        return tot_loss

    for ep in range(e1):
        epoch(1, ep, e1, lr1)
    r = evaluate(model, device, test, probes)
    r.update(phase=1, epochs_clean=0, elapsed_s=time.time() - t0)
    hist.append(r)
    log(f"{schedule} s{seed} end phase1 acc={r['acc_clean']:.3f} sb={r['cc_shape_bias']:.3f} t={r['elapsed_s']:.0f}s")
    for ep in range(e2):
        epoch(2, ep, e2, lr2)
        if (eval_every2 and (ep + 1) % eval_every2 == 0) or ep + 1 == e2:
            r = evaluate(model, device, test, probes)
            r.update(phase=2, epochs_clean=ep + 1, elapsed_s=time.time() - t0)
            hist.append(r)
            log(f"{schedule} s{seed} clean+{ep+1} acc={r['acc_clean']:.3f} sb={r['cc_shape_bias']:.3f} t={r['elapsed_s']:.0f}s")
    return {"schedule": schedule, "seed": seed, "e1": e1, "e2": e2, "bs": bs,
            "lr1": lr1, "lr2": lr2, "wd": wd, "device": str(device), "history": hist}


def save_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1))
