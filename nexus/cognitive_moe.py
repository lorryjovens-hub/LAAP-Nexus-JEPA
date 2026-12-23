"""Research router: actual sparse expert dispatch, not dense masked execution."""
from __future__ import annotations

from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class CognitiveMoE(nn.Module):
    """Residual base plus four learned experts with top-1/top-2 sparse dispatch."""

    def __init__(self, width: int = 64, experts: int = 4, threshold: float = .5) -> None:
        super().__init__()
        if experts < 2 or not 0 <= threshold <= 1:
            raise ValueError("invalid router configuration")
        self.threshold = threshold
        self.router = nn.Linear(width + 2, experts)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width * 2), nn.GELU(), nn.Linear(width * 2, width))
            for _ in range(experts)
        )
        self.base = nn.Linear(width, width)

    def forward(self, h: Tensor, surprise: Tensor,
                demand: Tensor) -> tuple[Tensor, dict[str, Any]]:
        """Route each row to one or two experts and return outputs plus load statistics."""
        if h.ndim != 2 or surprise.shape != (len(h), 1) or demand.shape != surprise.shape:
            raise ValueError("invalid routing inputs")
        if not all(torch.isfinite(x).all() for x in (h, surprise, demand)):
            raise ValueError("nonfinite routing inputs")
        if ((surprise < 0) | (surprise > 1) | (demand < 0) | (demand > 1)).any():
            raise ValueError("routing signals must be normalized")
        probs = self.router(torch.cat((h, surprise, demand), -1)).softmax(-1)
        weights, ids = probs.topk(2, dim=-1)
        active = torch.cat((torch.ones_like(surprise, dtype=torch.bool),
                            (torch.maximum(surprise, demand) >= self.threshold)), 1)
        # Keep probability gradients even for top-1; residual base provides fallback.
        weights = weights * active
        out = self.base(h)
        counts = []
        for i, expert in enumerate(self.experts):
            rows, slots = torch.where((ids == i) & active)
            counts.append(len(rows))
            if len(rows):
                out = out.index_add(0, rows, expert(h[rows]) * weights[rows, slots, None])
        load = F.one_hot(ids, len(self.experts)).to(h.dtype) * active[..., None]
        frequency = load.sum((0, 1)) / active.sum()
        balance = len(self.experts) * (frequency.detach() * probs.mean(0)).sum()
        return out, {"balance": balance, "counts": counts, "active": active.sum(1),
                     "probabilities": probs}


def prediction_surprise(previous_prediction: Tensor, observation: Tensor,
                        scale: float = 1.) -> Tensor:
    """Only compare an already issued prediction with a now observed target."""
    if scale <= 0 or previous_prediction.shape != observation.shape:
        raise ValueError("invalid surprise inputs")
    error = (previous_prediction.detach() - observation.detach()).square().mean(-1, keepdim=True).sqrt()
    return error / (error + scale)
