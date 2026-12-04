"""per-image degradation levels for each training schedule.

t is the progress through phase 1 in [0, 1). every schedule returns one level
p per image (0 = most degraded, 1 = clean).

developmental: p = t, a linear ramp from newborn to adult.
reversed:      p = 1 - t. same marginal dose as developmental.
shuffled:      p ~ uniform(0, 1) per image, which is exactly the marginal
               distribution of p under the developmental ramp (t uniform), so
               the total degradation dose is matched and only the order differs.
clean:         p = 1.
late_only:     clean for t < 0.75, then the developmental ramp squeezed into
               the last 25% of phase 1. a quarter of the dose, given late.
"""
import torch

SCHEDULES = ("developmental", "reversed", "shuffled", "clean", "late_only")
LATE_START = 0.75


def levels(schedule: str, t: float, n: int, gen: torch.Generator | None = None,
           device="cpu") -> torch.Tensor:
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"t out of range: {t}")
    if schedule == "developmental":
        p = torch.full((n,), t)
    elif schedule == "reversed":
        p = torch.full((n,), 1.0 - t)
    elif schedule == "shuffled":
        p = torch.rand(n, generator=gen)
    elif schedule == "clean":
        p = torch.ones(n)
    elif schedule == "late_only":
        if t < LATE_START:
            p = torch.ones(n)
        else:
            p = torch.full((n,), (t - LATE_START) / (1.0 - LATE_START))
    else:
        raise ValueError(f"unknown schedule {schedule}")
    return p.to(device)
