"""Functional self-assessment from verified experience, not identity or permissions."""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .fabric import FabricModel


class SelfMemory(nn.Module):
    """Causal attention over bounded verified experience with masked unknown outcomes."""

    def __init__(self, width: int = 64, domains: int = 4, window: int = 16) -> None:
        super().__init__()
        if window < 1:
            raise ValueError("positive window required")
        self.window = window
        self.domain = nn.Embedding(domains, width)
        self.event = nn.Linear(2, width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.head = nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1))

    def forward(self, domain: Tensor, outcome: Tensor, verified: Tensor) -> Tensor:
        """Return per-step capability logits using only verified past events."""
        if (domain.ndim != 2 or outcome.shape != domain.shape or verified.shape != domain.shape
                or verified.dtype != torch.bool):
            raise ValueError("invalid experience shapes")
        if (not torch.isfinite(outcome[verified]).all()
                or ((outcome[verified] != 0) & (outcome[verified] != 1)).any()):
            raise ValueError("verified outcome must be binary")
        z = self.domain(domain)
        safe = torch.where(verified, outcome, torch.zeros_like(outcome))
        e = z + self.event(torch.stack((safe, verified.to(safe.dtype)), -1))
        predictions = []
        for t in range(domain.shape[1]):
            start = max(0, t - self.window)
            if t == 0:
                context = torch.zeros_like(z[:, t])
            else:
                valid = verified[:, start:t]
                score = ((self.query(z[:, t, None]) * self.key(e[:, start:t])).sum(-1)
                         / z.shape[-1] ** .5)
                weights = score.masked_fill(~valid, -1e4).softmax(-1) * valid
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-8)
                context = (weights.unsqueeze(-1) * self.value(e[:, start:t])).sum(1)
            predictions.append(self.head(torch.cat((z[:, t], context), -1)).squeeze(-1))
        return torch.stack(predictions, 1)

    def loss(self, domain: Tensor, outcome: Tensor, verified: Tensor) -> Tensor:
        """Binary cross-entropy on verified outcomes only."""
        p = self(domain, outcome, verified)
        if not verified.any():
            raise ValueError("no verified supervision")
        return F.binary_cross_entropy_with_logits(p[verified], outcome[verified])


def fixture(seed: int, n: int = 128, length: int = 24) -> tuple[Tensor, Tensor, Tensor]:
    """Synthetic per-domain ability histories with mostly verified outcomes."""
    g = torch.Generator().manual_seed(seed)
    domain = torch.randint(4, (n, length), generator=g)
    ability = torch.rand(n, 4, generator=g) * .8 + .1
    outcome = (torch.rand(n, length, generator=g) < ability.gather(1, domain)).float()
    verified = torch.rand(n, length, generator=g) > .15
    return domain, outcome, verified


@torch.no_grad()
def evaluate(model: SelfMemory,
             batch: tuple[Tensor, Tensor, Tensor]) -> dict[str, float]:
    """Return Brier score, ECE and the constant-0.5 Brier baseline."""
    d, y, v = batch
    p = model(d, y, v).sigmoid()[v]
    y = y[v]
    brier = (p - y).square().mean()
    ece = p.new_zeros(())
    for i in range(10):
        mask = (p >= i / 10) & (p < (i + 1) / 10 if i < 9 else p <= 1)
        if mask.any():
            ece += mask.float().mean() * (p[mask].mean() - y[mask].mean()).abs()
    return {"brier": float(brier), "ece": float(ece),
            "constant_half_brier": float((.5 - y).square().mean())}


class SelfNexus(FabricModel):
    """Fabric model plus causal capability estimation and a shared-bus residual."""

    def __init__(self, width: int = 64) -> None:
        super().__init__(width)
        self.experience = SelfMemory(width)
        # Shared cognitive bus receives the causal probability estimate.
        self.experience_input = nn.Linear(1, width)
        self.capability = nn.Linear(width, 1)

    def self_logits(self, d: Tensor, y: Tensor, v: Tensor) -> Tensor:
        """Combine direct experience logits with the cognitive bus readout."""
        p = self.experience(d, y, v)
        h, _ = self.nano.context(self.experience_input(p.unsqueeze(-1)))
        s, _, _ = self.bus(h)
        return p + self.capability(s).squeeze(-1)
