# Copyright (c) 2026 Niran Nataraj
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
"""Seeding, the learning-rate schedule, gradient clamping and the weight average used in training."""
from __future__ import annotations

import math
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cosine_lr(epoch: int, epochs: int, lr: float) -> float:
    """Learning rate of epoch `epoch` (1-based): cosine from `lr` in the first epoch to `lr`/100 in the last."""
    frac = (epoch - 1) / max(1, epochs - 1)
    return 0.01 * lr + 0.99 * lr * 0.5 * (1.0 + math.cos(math.pi * frac))


def clamp_gradients(optimizer: torch.optim.Optimizer, limit: float) -> None:
    """Clamp every gradient element to [-limit, limit], as PraNet and Polyp-PVT do."""
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.grad is not None:
                p.grad.data.clamp_(-limit, limit)


class WeightAverage:
    """Exponential moving average of the model's floating-point parameters; buffers are copied, not averaged.

    The decay at update t is min(decay, 1 - 1/(t + 1)), so the average starts as a running mean and does not keep
    the random initial weights of the decoder. The averaged weights are the ones evaluated."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.params = {n for n, p in model.named_parameters() if p.dtype.is_floating_point}
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        d = min(self.decay, 1.0 - 1.0 / (self.updates + 1.0))
        state = model.state_dict()
        for k, v in self.shadow.items():
            if k in self.params:
                v.mul_(d).add_(state[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(state[k])
        self.updates += 1

    def state_dict(self) -> dict:
        return {k: v.clone() for k, v in self.shadow.items()}
