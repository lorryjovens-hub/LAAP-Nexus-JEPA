"""Offline adapter for CognitiveStateSnapshot.to_dict(); no live collection."""
from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .neural_bus import CognitiveJoint

NEEDS = ("competence", "autonomy", "relatedness", "certainty", "growth")
FOCUS = ("user", "task", "self", "environment", "memory", "planning", "learning", "idle")
VALENCE = ("positive_high", "positive_mild", "neutral", "negative_mild", "negative_high",
           "curious", "confused")


def unit(x: Any) -> float:
    """Validate a normalized [0, 1] number and return it as a float."""
    if type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1:
        raise ValueError("invalid normalized state")
    return float(x)


def _field(container: Any, key: str, path: str) -> Any:
    if not isinstance(container, dict):
        raise ValueError(f"snapshot field must be an object: {path or '<root>'}")
    if key not in container:
        raise ValueError(f"missing snapshot field: {path}{key}")
    return container[key]


def _object(container: Any, key: str, path: str) -> dict:
    value = _field(container, key, path)
    if not isinstance(value, dict):
        raise ValueError(f"snapshot field must be an object: {path}{key}")
    return value


def encode_snapshot(s: dict[str, Any]) -> Tensor:
    """Project an allowlisted snapshot dict into 27 numeric/categorical features."""
    n = _object(s, "needs", "")
    e = _object(s, "emotion", "")
    a = _object(s, "attention", "")
    focus = _field(a, "focus", "attention.")
    valence = _field(e, "valence", "emotion.")
    if focus not in FOCUS or valence not in VALENCE:
        raise ValueError("unknown cognitive category")
    err = _field(s, "prediction_error", "")
    values = ([unit(_field(n, k, "needs.")) for k in NEEDS]
              + [unit(_field(e, "arousal", "emotion.")), unit(_field(e, "dominance", "emotion.")),
                 unit(_field(a, "intensity", "attention.")),
                 unit(_field(s, "self_presence", "")), unit(_field(s, "curiosity", "")),
                 0. if err is None else unit(err), float(err is not None)])
    # 12 numeric features + 8 focus + 7 valence = 27.
    return torch.tensor(values
                        + [float(focus == k) for k in FOCUS]
                        + [float(valence == k) for k in VALENCE])


WIDTH = 27


def compile_episode(ep: dict[str, Any]) -> tuple[Tensor, Tensor]:
    """Validate a consented snapshot episode and return features plus relative intervals."""
    if (set(ep) != {"schema", "training_allowed", "source", "snapshots"}
            or ep["schema"] != "laap-bus-v1" or ep["training_allowed"] is not True
            or ep["source"] not in ("synthetic", "authorized_export")):
        raise ValueError("explicit export authorization required")
    rows = ep["snapshots"]
    if not 2 <= len(rows) <= 256:
        raise ValueError("invalid episode length")
    times = [_field(s, "timestamp", "") for s in rows]
    if (any(type(t) not in (int, float) or not math.isfinite(t) for t in times)
            or any(b <= a for a, b in zip(times, times[1:]))):
        raise ValueError("timestamps must increase")
    # Only relative intervals and numeric/categorical allowlist survive.
    dt = torch.tensor([0.] + [b - a for a, b in zip(times, times[1:])], dtype=torch.float32)
    if not torch.isfinite(dt).all():
        raise ValueError("invalid interval")
    return torch.stack([encode_snapshot(s) for s in rows]), dt


class FabricModel(CognitiveJoint):
    """Joint cognitive model with an engineered snapshot encoder and forecast head."""

    def __init__(self, width: int = 64) -> None:
        super().__init__(width)
        self.snapshot_encoder = nn.Linear(WIDTH + 1, width)
        self.snapshot_head = nn.Linear(width, WIDTH)

    def forecast(self, x: Tensor, dt: Tensor) -> Tensor:
        """Forecast the next allowed snapshot features from causal history."""
        if x.ndim != 3 or x.shape[-1] != WIDTH or dt.shape != x.shape[:2]:
            raise ValueError("invalid snapshot batch")
        z = self.snapshot_encoder(torch.cat((x, dt.log1p().unsqueeze(-1)), -1))
        h, _ = self.nano.context(z)
        s, _, _ = self.bus(h)
        return self.snapshot_head(s)

    def snapshot_loss(self, x: Tensor, dt: Tensor) -> Tensor:
        """Supervised next-snapshot loss; the presence mask exempts the error feature."""
        p = self.forecast(x[:, :-1], dt[:, :-1])
        y = x[:, 1:]
        mask = y[..., 11]
        numeric = F.mse_loss(p[..., :10].sigmoid(), y[..., :10])
        error = ((p[..., 10].sigmoid() - y[..., 10]).square() * mask).sum() / mask.sum().clamp_min(1)
        presence = F.binary_cross_entropy_with_logits(p[..., 11], mask)
        focus = F.cross_entropy(p[..., 12:20].flatten(0, 1), y[..., 12:20].argmax(-1).flatten())
        valence = F.cross_entropy(p[..., 20:].flatten(0, 1), y[..., 20:].argmax(-1).flatten())
        return numeric + error + presence + focus + valence
