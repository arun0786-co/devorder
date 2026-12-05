"""time one cpu training step (batch 256, augment + degrade + forward/backward) on random data.

  .venv/bin/python scripts/time_step.py
"""
import time

import torch
import torch.nn.functional as F

from devorder.degrade import degrade
from devorder.model import SmallResNet
from devorder.train import augment, normalize


def main(bs=256, reps=5, threads=4):
    torch.set_num_threads(threads)
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)
    model = SmallResNet()
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9)
    x8 = torch.randint(0, 256, (bs, 3, 32, 32), dtype=torch.uint8)
    y = torch.randint(0, 10, (bs,))

    def prep():
        return degrade(augment(x8.float() / 255.0, gen), torch.rand(bs, generator=gen))

    def step():
        loss = F.cross_entropy(model(normalize(prep())), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    step()  # warm up
    t = time.time()
    for _ in range(reps):
        step()
    s = (time.time() - t) / reps
    t = time.time()
    for _ in range(reps):
        prep()
    d = (time.time() - t) / reps
    print(f"params {sum(p.numel() for p in model.parameters())}")
    print(f"step {s:.2f} s (augment + degrade {d:.3f} s), {threads} threads, batch {bs}")
    print(f"50k epoch {50000 // bs} steps, about {50000 // bs * s / 60:.1f} min")


if __name__ == "__main__":
    main()
