"""Proposal-only cognitive runtime. No device I/O, network calls or auto-execution."""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor


@dataclass(frozen=True)
class BodyCapability:
    """Caller-supplied action bounds; authorization lives outside this module."""

    body_id: str
    action_min: tuple[float, ...]
    action_max: tuple[float, ...]
    max_horizon: int

    def validate(self, plans: Tensor) -> Tensor:
        """Return a per-plan boolean mask for bounded, finite plans."""
        if (not self.body_id or self.max_horizon < 1 or not self.action_min
                or len(self.action_min) != len(self.action_max)):
            raise ValueError("invalid capability")
        if (plans.ndim != 3 or plans.shape[0] < 1
                or not 1 <= plans.shape[1] <= self.max_horizon
                or plans.shape[-1] != len(self.action_min)):
            raise ValueError("invalid plan shape")
        lo = plans.new_tensor(self.action_min)
        hi = plans.new_tensor(self.action_max)
        if (not torch.isfinite(lo).all() or not torch.isfinite(hi).all()
                or (lo > hi).any() or not torch.isfinite(plans).all()):
            raise ValueError("invalid action bounds")
        return ((plans >= lo) & (plans <= hi)).all(dim=(1, 2))


@dataclass(frozen=True)
class Proposal:
    """A ranked candidate proposal; never an execution command."""

    body_id: str
    model_id: str
    status: str
    expert: str
    candidate_index: int | None
    expected_cost: float | None
    uncertainty: float | None
    reason: str


@torch.no_grad()
def propose(head: Any, state: Tensor, goal: Tensor, plans: Tensor, capability: BodyCapability,
            model_id: str, *, risk_weight: float, uncertainty_limit: float,
            samples: int = 64, seed: int = 0) -> Proposal:
    """Rank caller-supplied actions using expected terminal latent distance and risk.

    The caller calibrates the threshold and independently authorizes any execution.
    """
    if (not model_id or not math.isfinite(risk_weight) or not math.isfinite(uncertainty_limit)
            or min(risk_weight, uncertainty_limit) < 0):
        raise ValueError("invalid policy")
    if (state.ndim != 1 or goal.shape != state.shape
            or not torch.isfinite(state).all() or not torch.isfinite(goal).all()):
        raise ValueError("invalid state or goal")
    valid = capability.validate(plans)
    ids = valid.nonzero().flatten()
    if not len(ids):
        return Proposal(capability.body_id, model_id, "abstain", "harness", None, None, None,
                        "no bounded candidate")
    chosen = plans[ids]
    g = torch.Generator(device=state.device).manual_seed(seed)
    outcomes = head.rollout(state.expand(len(ids), -1), chosen, samples, g)[:, :, -1]
    costs = (outcomes - goal).square().mean(-1)
    avg = costs.mean(-1)
    unc = costs.std(-1, unbiased=False)
    if not torch.isfinite(avg).all() or not torch.isfinite(unc).all():
        return Proposal(capability.body_id, model_id, "abstain", "harness", None, None, None,
                        "nonfinite prediction")
    j = int((avg + risk_weight * unc).argmin())
    u = float(unc[j])
    c = float(avg[j])
    if u > uncertainty_limit:
        return Proposal(capability.body_id, model_id, "abstain", "verification", None, c, u,
                        "uncertainty exceeds caller threshold")
    return Proposal(capability.body_id, model_id, "proposed", "action", int(ids[j]), c, u,
                    "requires external authorization")


@dataclass(frozen=True)
class ExperienceReceipt:
    """Metadata receipt for an explicitly consented, independently verified experience."""

    trajectory_id: str
    model_id: str
    body_id: str
    consent_scope: str
    evidence_digest: str
    verified: bool
    source: str
    license_id: str

    def append(self, path: str | Path) -> None:
        """Append the metadata-only receipt as one JSON line."""
        # Metadata only; not proof of consent or independent evidence verification.
        if self.consent_scope != "model-research" or self.verified is not True:
            raise PermissionError("requires explicit research consent and verified result")
        if len(self.evidence_digest) != 64 or any(c not in "0123456789abcdef" for c in self.evidence_digest):
            raise ValueError("expected SHA-256 digest")
        if not all((self.trajectory_id, self.model_id, self.body_id, self.source, self.license_id)):
            raise ValueError("missing provenance")
        with Path(path).open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(self), ensure_ascii=False, allow_nan=False) + "\n")
