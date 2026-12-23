"""Synthetic multi-body world; predictions are not execution authorization."""
from __future__ import annotations

import torch
from torch import Tensor, nn

from .self_memory import SelfNexus


class BodyNexus(SelfNexus):
    """Capability-conditioned body dynamics with independent per-slot GRU state."""

    def __init__(self, width: int = 64) -> None:
        super().__init__(width)
        self.body_encoder = nn.Linear(4, width)
        self.body_observation = nn.Linear(2, width)
        self.body_state = nn.GRUCell(width, width)
        self.body_head = nn.Linear(width, 2)

    def body_forecast(self, obs: Tensor, actions: Tensor, body: Tensor,
                      capabilities: Tensor) -> tuple[Tensor, Tensor]:
        """Forecast next body observations using only each slot's own recurrent state."""
        # obs [B,T,2], actions [B,T,8], body [B,T], capabilities [B,4,4]
        b, t, _ = obs.shape
        if actions.shape != (b, t, 8) or body.shape != (b, t) or capabilities.shape != (b, 4, 4):
            raise ValueError("invalid body batch")
        if body.dtype != torch.long or ((body < 0) | (body >= 4)).any():
            raise ValueError("invalid body slot")
        states = obs.new_zeros(b, 4, self.nano.width)
        outputs = []
        for i in range(t):
            idx = body[:, i, None, None]
            old = states.gather(1, idx.expand(-1, 1, self.nano.width))[:, 0]
            cap = capabilities.gather(1, idx.expand(-1, 1, 4))[:, 0]
            z = self.body_observation(obs[:, i]) + self.body_encoder(cap)
            h = self.body_state(z, old)
            states = states.scatter(1, idx.expand(-1, 1, self.nano.width), h[:, None])
            p = self.nano.rollout(h, actions[:, i:i + 1], obs.new_ones(b, 1, 1))[:, 0]
            outputs.append(self.body_head(p))
        return torch.stack(outputs, 1), states


def fixture(seed: int, n: int = 128,
            t: int = 16) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Generate synthetic multi-body trajectories with per-slot state isolation."""
    g = torch.Generator().manual_seed(seed)
    caps = torch.rand(n, 4, 4, generator=g) * .8 + .2
    body = torch.randint(4, (n, t), generator=g)
    actions = torch.rand(n, t, 8, generator=g) * 2 - 1
    states = torch.zeros(n, 4, 2)
    obs = []
    targets = []
    for i in range(t):
        idx = body[:, i, None, None]
        s = states.gather(1, idx.expand(-1, 1, 2))[:, 0]
        c = caps.gather(1, idx.expand(-1, 1, 4))[:, 0]
        nxt = s * c[:, :2] + actions[:, i, :2] * c[:, 2:]
        obs.append(s)
        targets.append(nxt)
        states = states.scatter(1, idx.expand(-1, 1, 2), nxt[:, None])
    return torch.stack(obs, 1), actions, body, caps, torch.stack(targets, 1)
