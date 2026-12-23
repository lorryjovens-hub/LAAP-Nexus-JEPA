"""Causal multimodal CPC research prototype (synthetic media, not a foundation model)."""
from __future__ import annotations

import copy

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .native_media import validate_token_ids


class MediaEncoder(nn.Module):
    """Encode four synchronized modalities and fuse them with availability flags."""

    def __init__(self, width: int = 48, vocab: int = 32) -> None:
        super().__init__()
        self.vocab = vocab
        self.vision = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.GELU(),
                                    nn.Flatten(), nn.Linear(8 * 8 * 8, width))
        self.audio = nn.Sequential(nn.Conv1d(1, 8, 5, padding=2), nn.GELU(),
                                   nn.Flatten(), nn.Linear(8 * 32, width))
        self.text = nn.Embedding(vocab, width)
        self.sensor = nn.Linear(2, width)
        self.fusion = nn.Sequential(nn.Linear(4 * width + 4, width), nn.LayerNorm(width))

    def forward(self, image: Tensor, audio: Tensor, token: Tensor, sensor: Tensor,
                available: Tensor) -> Tensor:
        """Encode one batch of frames; absent inputs are masked before encoding."""
        b, t = token.shape
        if (image.shape != (b, t, 1, 8, 8) or audio.shape != (b, t, 1, 32)
                or sensor.shape != (b, t, 2) or available.shape != (b, t, 4)
                or available.dtype != torch.bool):
            raise ValueError("invalid media contract")
        if available[..., 2].any():
            validate_token_ids(token[available[..., 2]], self.vocab)
        # Mask before encoding: absent inputs are inert, including invalid token IDs.
        def masked(x, i):
            m = available[..., i]
            while m.ndim < x.ndim:
                m = m.unsqueeze(-1)
            return torch.where(m, x, torch.zeros_like(x))

        image, audio = masked(image, 0), masked(audio, 1)
        token, sensor = masked(token, 2), masked(sensor, 3)
        if not all(torch.isfinite(x).all() for x in (image, audio, sensor)):
            raise ValueError("nonfinite observed media")
        parts = (self.vision(image.flatten(0, 1)).reshape(b, t, -1),
                 self.audio(audio.flatten(0, 1)).reshape(b, t, -1),
                 self.text(token), self.sensor(sensor))
        return self.fusion(torch.cat([p * available[..., i, None] for i, p in enumerate(parts)]
                                     + [available.to(sensor.dtype)], -1))


class OmniCPC(nn.Module):
    """Shared recurrent state with distinct prediction and output heads.

    Forward consumes observed frames and *incoming* executed actions.
    Predict consumes hypothetical outgoing actions; it never commits them.
    State is caller-owned and must not cross agent/body/model-version boundaries.
    """

    def __init__(self, width: int = 48, vocab: int = 32, history: bool = True,
                 conditioned: bool = True) -> None:
        super().__init__()
        self.width, self.vocab = width, vocab
        self.history, self.conditioned = history, conditioned
        self.encoder = MediaEncoder(width, vocab)
        self.target = copy.deepcopy(self.encoder).requires_grad_(False)
        self.memory = nn.GRUCell(width + 2, width)
        self.dynamics = nn.Sequential(nn.Linear(width + 2, width * 2), nn.GELU(),
                                      nn.Linear(width * 2, width))
        self.text_head = nn.Linear(width, vocab)
        self.audio_head = nn.Linear(width, 32)
        self.visual_head = nn.Linear(width, 64)
        self.sensor_head = nn.Linear(width, 2)

    def forward(self, media: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
                incoming: Tensor, dt: Tensor,
                state: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Consume observed frames and incoming actions; return states and final memory."""
        z = self.encoder(*media)
        b, t, _ = z.shape
        if incoming.shape != (b, t, 1) or dt.shape != (b, t, 1) or t < 1:
            raise ValueError("invalid action/time shape")
        if not torch.isfinite(incoming).all() or not torch.isfinite(dt).all() or (dt < 0).any():
            raise ValueError("invalid action/time values")
        h = z.new_zeros(b, self.width) if state is None else state
        if h.shape != (b, self.width) or not torch.isfinite(h).all():
            raise ValueError("invalid state")
        outputs = []
        for i in range(t):
            a = incoming[:, i] if self.conditioned else torch.zeros_like(incoming[:, i])
            h = self.memory(torch.cat((z[:, i], a, dt[:, i]), -1),
                            h if self.history else torch.zeros_like(h))
            outputs.append(h)
        return torch.stack(outputs, 1), h

    def predict(self, h: Tensor, action: Tensor, dt: Tensor) -> Tensor:
        """Predict the next latent for hypothetical actions; never commits them."""
        if h.shape[:-1] + (1,) != action.shape or dt.shape != action.shape:
            raise ValueError("invalid candidate shape")
        if not torch.isfinite(action).all() or not torch.isfinite(dt).all() or (dt < 0).any():
            raise ValueError("invalid candidate")
        a = action if self.conditioned else torch.zeros_like(action)
        return self.dynamics(torch.cat((h, a, dt), -1))

    @torch.no_grad()
    def update_teacher(self, decay: float = .99) -> None:
        """EMA-update the stop-gradient target encoder."""
        if not 0 <= decay < 1:
            raise ValueError("invalid EMA decay")
        for q, p in zip(self.target.parameters(), self.encoder.parameters()):
            q.lerp_(p, 1 - decay)

    def losses(self, media: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
               actions: Tensor, dt: Tensor) -> dict[str, Tensor]:
        """Causal next-latent prediction plus masked per-modality reconstruction losses."""
        # media T+1; outgoing action and interval T; incoming action of frame 0 is zero.
        image, audio, token, sensor, available = media
        incoming = F.pad(actions, (0, 0, 1, 0))
        elapsed = F.pad(dt, (0, 0, 1, 0))
        h, _ = self(tuple(x[:, :-1] for x in media), incoming[:, :-1], elapsed[:, :-1])
        p = self.predict(h, actions, dt)
        with torch.no_grad():
            target = self.target(*(x[:, 1:] for x in media))

        def masked_mse(pred, true, mask):
            # Targets absent at a timestep must not influence loss.
            diff = torch.where(mask[..., None], pred - true, torch.zeros_like(pred))
            return diff.square().sum() / (mask.sum().clamp_min(1) * pred.shape[-1])

        m = available[:, 1:]
        latent = masked_mse(p, target, m.any(-1))
        online = self.encoder(*(x[:, :-1] for x in media))
        valid = online[available[:, :-1].any(-1)]
        var = (F.relu(1 - valid.std(dim=0, unbiased=False)).mean()
               if len(valid) > 1 else online.sum() * 0)
        labels = torch.where(m[..., 2], token[:, 1:], torch.zeros_like(token[:, 1:]))
        ce = F.cross_entropy(self.text_head(p).flatten(0, 1), labels.flatten(), reduction="none")
        text = (ce * m[..., 2].flatten()).sum() / m[..., 2].sum().clamp_min(1)
        return {"latent": latent, "variance": var, "text": text,
                "audio": masked_mse(self.audio_head(p), audio[:, 1:].flatten(2), m[..., 1]),
                "vision": masked_mse(self.visual_head(p), image[:, 1:].flatten(2), m[..., 0]),
                "sensor": masked_mse(self.sensor_head(p), sensor[:, 1:], m[..., 3])}
