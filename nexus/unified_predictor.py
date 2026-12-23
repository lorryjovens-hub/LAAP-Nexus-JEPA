"""Bounded recurrent attention and multi-horizon EMA prediction."""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .native_media import NativeMedia


class UnifiedPredictor(nn.Module):
    """Fuse native media, run a bounded attention cache plus GRU, and roll out candidates."""

    def __init__(self, width: int = 64, window: int = 8, horizons: tuple[int, ...] = (1, 2, 4)) -> None:
        super().__init__()
        if window < 1 or not horizons or min(horizons) < 1:
            raise ValueError("invalid context or horizons")
        self.width, self.window, self.horizons = width, window, tuple(horizons)
        self.media = NativeMedia(width=width)
        self.target = copy.deepcopy(self.media).requires_grad_(False)
        self.attention = nn.MultiheadAttention(width, 4, batch_first=True)
        self.memory = nn.GRUCell(width, width)
        self.norm = nn.LayerNorm(width)
        self.transition = nn.GRUCell(9, width)
        self.readout = nn.Linear(width, width)
        self.sensor = nn.Linear(width, 2)

    def encode(self, images: Tensor, audio: Tensor, words: Tensor, actions: Tensor,
               times: Tensor, teacher: bool = False) -> Tensor:
        """Encode synchronized media windows into a timed latent sequence."""
        b, t = words.shape
        enc = self.target if teacher else self.media
        im = enc.images(images.flatten(0, 1)).mean(1).reshape(b, t, -1)
        au, _ = enc.waveform(audio.flatten(0, 1))
        au = au.mean(1).reshape(b, t, -1)
        z = (im + au + enc.words(words) + enc.actions(actions)) / 4
        return enc.timed(z, times)

    def context(self, z: Tensor,
                state: tuple[Tensor, Tensor] | None = None) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Process latents causally with a fixed-size attention cache and recurrent state."""
        b, t, w = z.shape
        if t < 1 or w != self.width:
            raise ValueError("invalid context")
        if state is None:
            h = z.new_zeros(b, w)
            cache = z[:, :0]
        else:
            h, cache = state
            if (h.shape != (b, w) or cache.ndim != 3 or cache.shape[0] != b
                    or cache.shape[2] != w or cache.shape[1] > self.window):
                raise ValueError("invalid state")
        outputs = []
        for x in z.unbind(1):
            cache = torch.cat((cache, x[:, None]), 1)[:, -self.window:]
            a, _ = self.attention(x[:, None], cache, cache, need_weights=False)
            h = self.memory(self.norm(x + a[:, 0]), h)
            outputs.append(h)
        return torch.stack(outputs, 1), (h, cache)

    def rollout(self, h: Tensor, actions: Tensor, dt: Tensor) -> Tensor:
        """Roll hypothetical action sequences forward without mutating caller state."""
        if (actions.shape[:-2] != h.shape[:-1] or actions.shape[-1] != 8
                or dt.shape != (*actions.shape[:-1], 1)):
            raise ValueError("invalid rollout shape")
        if not torch.isfinite(actions).all() or not torch.isfinite(dt).all() or (dt < 0).any():
            raise ValueError("invalid rollout values")
        shape = h.shape
        h = h.reshape(-1, self.width)
        outputs = []
        for a, d in zip(actions.unbind(-2), dt.unbind(-2)):
            h = self.transition(torch.cat((a, d), -1).reshape(-1, 9), h)
            outputs.append(self.readout(h).reshape(shape))
        return torch.stack(outputs, -2)

    @torch.no_grad()
    def update_teacher(self, decay: float = .99) -> None:
        """EMA-update the stop-gradient target encoder."""
        if not 0 <= decay < 1:
            raise ValueError("invalid decay")
        for q, p in zip(self.target.parameters(), self.media.parameters()):
            q.lerp_(p, 1 - decay)

    def losses(self, images: Tensor, audio: Tensor, words: Tensor, actions: Tensor,
               times: Tensor, sensors: Tensor) -> dict[str, Tensor]:
        """Multi-horizon latent and sensor prediction losses with variance regularization."""
        # actions[t] is outgoing; only incoming actions enter observed context.
        incoming = F.pad(actions[:, :-1], (0, 0, 1, 0))
        z = self.encode(images, audio, words, incoming, times)
        h, _ = self.context(z)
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
        variance = F.relu(1 - z.flatten(0, 1).std(0, unbiased=False)).mean()
        return {"latent": torch.stack(latent).mean(), "sensor": torch.stack(physical).mean(),
                "variance": variance}
