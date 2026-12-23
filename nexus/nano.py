"""Joint research model; token IDs are external, not a natural language tokenizer."""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .cognitive_moe import CognitiveMoE, prediction_surprise
from .unified_predictor import UnifiedPredictor


class NexusNano(UnifiedPredictor):
    """Shared Nano backbone with sparse cognitive routing and symbol/token heads."""

    def __init__(self, width: int = 64, window: int = 8) -> None:
        super().__init__(width=width, window=window)
        self.moe = CognitiveMoE(width)
        self.language = nn.Linear(width, 4096)
        self.symbol = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, width))
        self.symbol_teacher = copy.deepcopy(self.symbol).requires_grad_(False)
        self.symbol_readout = nn.Linear(width, 4)

    def routed_context(self, z: Tensor, incoming: Tensor, times: Tensor,
                       demand: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Run the backbone, then sparse experts with surprise and demand routing."""
        if (incoming.shape != (*z.shape[:2], 8) or times.shape != z.shape[:2]
                or demand.shape != (*z.shape[:2], 1)):
            raise ValueError("invalid sequence")
        h, _ = self.context(z)
        routed = []
        balances = []
        budgets = []
        for i in range(z.shape[1]):
            if i == 0:
                s = z.new_zeros((len(z), 1))
            else:
                dt = (times[:, i] - times[:, i - 1])[:, None, None]
                with torch.no_grad():
                    prior = self.rollout(routed[-1], incoming[:, i:i + 1], dt)[:, 0]
                    s = prediction_surprise(prior, z[:, i])
            r, info = self.moe(h[:, i], s, demand[:, i])
            routed.append(h[:, i] + r)
            balances.append(info["balance"])
            budgets.append(info["active"].float().mean())
        return torch.stack(routed, 1), torch.stack(balances).mean(), torch.stack(budgets).mean()

    def media_losses(self, images: Tensor, audio: Tensor, words: Tensor, actions: Tensor,
                     times: Tensor, sensors: Tensor) -> dict[str, Tensor]:
        """Multi-horizon media latent prediction plus token and variance losses."""
        incoming = F.pad(actions[:, :-1], (0, 0, 1, 0))
        z = self.encode(images, audio, words, incoming, times)
        h, balance, budget = self.routed_context(
            z, incoming, times, z.new_zeros((*z.shape[:2], 1))
        )
        with torch.no_grad():
            target = self.encode(images, audio, words, incoming, times, teacher=True)
        latent = []
        physical = []
        for k in self.horizons:
            n = z.shape[1] - k
            if n <= 0:
                continue
            a = torch.stack([actions[:, i:i + n] for i in range(k)], 2)
            d = torch.stack([(times[:, i + 1:i + n + 1] - times[:, i:i + n]).unsqueeze(-1)
                             for i in range(k)], 2)
            p = self.rollout(h[:, :n], a, d)[:, :, -1]
            latent.append(F.mse_loss(p, target[:, k:]))
            physical.append(F.mse_loss(self.sensor(p), sensors[:, k:]))
        if not latent:
            raise ValueError("episode too short")
        return {"latent": torch.stack(latent).mean(),
                "sensor": torch.stack(physical).mean(),
                "token": F.cross_entropy(self.language(h[:, :-1]).reshape(-1, 4096),
                                         words[:, 1:].reshape(-1)),
                "variance": F.relu(1 - z.flatten(0, 1).std(0, unbiased=False)).mean(),
                "balance": balance, "budget": budget}

    def math_losses(self, x: Tensor, y: Tensor) -> dict[str, Tensor]:
        """Shared-backbone affine math prediction losses and symbol readout."""
        z = self.symbol(x)
        h, balance, budget = self.routed_context(
            z[:, None], z.new_zeros((len(z), 1, 8)), z.new_zeros((len(z), 1)),
            z.new_ones((len(z), 1, 1)),
        )
        a = torch.eye(8, device=z.device, dtype=z.dtype).expand(len(z), -1, -1)
        p = self.rollout(h.expand(-1, 8, -1), a[:, :, None],
                         z.new_ones((len(z), 8, 1, 1)))[:, :, 0]
        with torch.no_grad():
            target = self.symbol_teacher(y)
        return {"latent": F.mse_loss(p, target),
                "symbol": F.smooth_l1_loss(self.symbol_readout(p), y),
                "variance": F.relu(1 - z.std(0, unbiased=False)).mean(),
                "balance": balance, "budget": budget}

    @torch.no_grad()
    def update_teacher(self, decay: float = .99) -> None:
        """EMA-update both media and symbol target encoders."""
        super().update_teacher(decay)
        for q, p in zip(self.symbol_teacher.parameters(), self.symbol.parameters()):
            q.lerp_(p, 1 - decay)

    def parameter_counts(self) -> dict[str, int]:
        """Return total and trainable parameter counts."""
        return {"total": sum(p.numel() for p in self.parameters()),
                "trainable": sum(p.numel() for p in self.parameters() if p.requires_grad)}
