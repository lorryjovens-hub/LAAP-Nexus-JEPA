"""Learned cognitive policy model; outputs proposals only, never dispatches."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .lctf import ACTIONS, FEATURES
from .nano import NexusNano


class LCAD(nn.Module):
    """Event encoder plus the shared Nano backbone, with policy and recall heads."""

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.nano = NexusNano(width)
        self.events = nn.Linear(FEATURES, width)
        self.policy = nn.Linear(width, len(ACTIONS))
        self.recall = nn.Linear(width, 3)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return policy logits, recall logits, load balance and expert budget."""
        b, t, _ = x.shape
        z = self.events(x)
        actions = z.new_zeros((b, t, 8))
        times = torch.arange(t, device=z.device, dtype=z.dtype).expand(b, -1)
        h, balance, budget = self.nano.routed_context(
            z, actions, times, z.new_zeros((b, t, 1))
        )
        return self.policy(h), self.recall(h), balance, budget
