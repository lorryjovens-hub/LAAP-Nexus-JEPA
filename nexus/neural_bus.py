"""Learned cognitive state is advisory; never grants permissions."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .lcad import LCAD
from .objectives import nano_objective

STATE_FIELDS = ("progress", "approval_granted", "approval_denied", "terminal_receipt")


def state_targets(x: Tensor) -> Tensor:
    """Project LCTF one-hot events into progress, approval and terminal-receipt targets."""
    # LCTF one-hot layout: phase, goal, approval, receipt.
    return torch.stack((x[..., 0:4].argmax(-1) / 3.,
                        x[..., 10], x[..., 11], x[..., 13] + x[..., 14]), -1)


class NeuralBus(nn.Module):
    """Gated recurrent cognitive state with a small supervised readout."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.cell = nn.GRUCell(width, width)
        self.gate = nn.Linear(2 * width, width)
        self.readout = nn.Linear(width, len(STATE_FIELDS))

    def forward(self, h: Tensor,
                state: Tensor | None = None) -> tuple[Tensor, Tensor, Tensor]:
        """Run the gated bus over a sequence; return states, readout and final state."""
        if h.ndim != 3 or h.shape[1] == 0:
            raise ValueError("nonempty sequence required")
        s = h.new_zeros((len(h), h.shape[-1])) if state is None else state
        if s.shape != (len(h), h.shape[-1]):
            raise ValueError("invalid bus state")
        out = []
        for v in h.unbind(1):
            candidate = self.cell(v, s)
            gate = self.gate(torch.cat((v, s), -1)).sigmoid()
            s = s + gate * (candidate - s)
            out.append(s)
        states = torch.stack(out, 1)
        return states, self.readout(states), s


class CognitiveJoint(LCAD):
    """Share one Nano backbone across media, desktop, math and cognitive replay."""

    def __init__(self, width: int = 64) -> None:
        super().__init__(width)
        self.bus = NeuralBus(width)

    def cognitive(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return policy, recall, bus readout, load balance and expert budget."""
        b, t, _ = x.shape
        z = self.events(x)
        a = z.new_zeros((b, t, 8))
        times = torch.arange(t, device=z.device, dtype=z.dtype).expand(b, -1)
        h, balance, budget = self.nano.routed_context(z, a, times, z.new_zeros((b, t, 1)))
        s, readout, _ = self.bus(h)
        return self.policy(h + s), self.recall(s), readout, balance, budget

    def forward(self, media: tuple[Tensor, ...], desktop: tuple[Tensor, ...],
                math: tuple[Tensor, ...],
                cognition: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, dict[str, Tensor]]:
        """Equal-weight joint loss across four synthetic replay domains."""
        x, y, g = cognition
        p, r, s, b, budget = self.cognitive(x)
        policy = F.cross_entropy(p.flatten(0, 1), y.flatten())
        recall = F.cross_entropy(r.flatten(0, 1), g.flatten())
        state = F.binary_cross_entropy_with_logits(s, state_targets(x))
        cog = policy + .3 * recall + .5 * state + .01 * b
        a = nano_objective(self.nano.media_losses(*media))
        d = nano_objective(self.nano.media_losses(*desktop))
        m = nano_objective(self.nano.math_losses(*math))
        loss = (a + d + m + cog) / 4
        return loss, {"media": a.detach(), "desktop": d.detach(), "math": m.detach(),
                      "policy": policy.detach(), "recall": recall.detach(),
                      "bus": state.detach(),
                      "accuracy": (p.argmax(-1) == y).float().mean().detach(),
                      "budget": budget.detach()}
