"""CPU integration benchmark: multi-world predictive control vs plain baselines.

Synthetic, partially observed worlds only. The observed stream is the position;
velocity and world parameters are hidden and must be inferred from history.
Compares the repository's UnifiedPredictor against linear, GRU and causal
Transformer baselines trained on identical trajectories, with next-state
prediction, paired action-effect, OOD, conformal coverage and closed-loop
control metrics. No real data, device I/O or deployment claim.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .artifacts import ensure_fresh, write_json_atomic
from .unified_predictor import UnifiedPredictor

FAMILIES = ("damped", "sine", "tanh")
MODELS = ("linear", "gru", "transformer", "nexus", "gru_matched")
MATCHED_GRU_WIDTH = 224
IMAGE = 16
AUDIO = 320
PROBES = (3, 6, 9)


def advance(state: Tensor, action: Tensor, dt: Tensor, family: Tensor,
            damping: Tensor, gain: Tensor, coupling: Tensor) -> Tensor:
    """One vectorized partial-observation world step on stacked (x, v) states."""
    x, v = state[..., 0], state[..., 1]
    force = torch.where(
        family == 1,
        coupling * torch.sin(2 * x),
        torch.where(family == 2, coupling * torch.tanh(2 * x), torch.zeros_like(x)),
    )
    nv = damping * v + dt * (gain * action + force)
    nx = x + dt * nv
    return torch.stack((nx, nv), -1)


def _sample_world(generator: torch.Generator, n: int, ood: bool):
    if ood:
        family = torch.full((n,), 2, dtype=torch.long)
        damping = torch.rand(n, generator=generator) * .2 + .5
        gain = torch.rand(n, generator=generator) * .3 + .9
        coupling = torch.rand(n, generator=generator) * .2 + .15
    else:
        family = torch.randint(0, 2, (n,), generator=generator)
        damping = torch.rand(n, generator=generator) * .18 + .72
        gain = torch.rand(n, generator=generator) * .4 + .5
        coupling = torch.where(family == 1,
                               torch.rand(n, generator=generator) * .15 + .05,
                               torch.zeros(n))
    return family, damping, gain, coupling


def fixture(seed: int, n: int, length: int = 13, *, ood: bool = False) -> dict[str, Tensor]:
    """Generate ``n`` trajectories of ``length`` states from randomly sampled worlds.

    ``actions[t]`` transitions ``states[t]`` to ``states[t+1]`` for ``t < length-1``.
    The final action and interval are zero padding and are never used as targets.
    """
    if length < 3:
        raise ValueError("length must be at least 3")
    g = torch.Generator().manual_seed(seed)
    family, damping, gain, coupling = _sample_world(g, n, ood)
    extent = 1.5 if ood else 1.0
    vscale = .8 if ood else .5
    x0 = (torch.rand(n, generator=g) * 2 - 1) * extent
    v0 = (torch.rand(n, generator=g) * 2 - 1) * vscale
    state = torch.stack((x0, v0), -1)
    steps = length - 1
    dt = torch.rand(n, steps, generator=g) * .5 + .5
    actions = (torch.rand(n, steps, generator=g) * 2 - 1) * (1.4 if ood else 1.0)
    states = []
    for t in range(steps):
        states.append(state)
        state = advance(state, actions[:, t], dt[:, t], family, damping, gain, coupling)
    states.append(state)
    states_t = torch.stack(states, 1)
    times = torch.cat((torch.zeros(n, 1), dt.cumsum(1)), 1)
    return {"states": states_t, "obs": states_t[..., :1],
            "actions": F.pad(actions, (0, 1)).unsqueeze(-1),
            "dt": F.pad(dt, (0, 1)).unsqueeze(-1), "times": times,
            "family": family, "damping": damping, "gain": gain, "coupling": coupling}


def media_from_positions(x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Deterministic toy media whose varying content is only the observed position."""
    n, length = x.shape
    grid = torch.linspace(-2, 2, IMAGE, device=x.device, dtype=x.dtype)
    bump = torch.exp(-4 * (grid.view(1, 1, IMAGE) - x.unsqueeze(-1)) ** 2)
    image = bump[:, :, None, None, :].expand(n, length, 3, IMAGE, IMAGE).contiguous()
    phase = torch.linspace(0, 6.28, AUDIO, device=x.device, dtype=x.dtype)
    audio = torch.sin(phase.view(1, 1, AUDIO) * (1.5 + .5 * x.unsqueeze(-1).tanh()))
    words = ((x.tanh() + 1) * 127.5).long().clamp(0, 255)
    return image, audio, words


def to_nexus_batch(data: dict[str, Tensor]) -> dict[str, Tensor]:
    """Attach the media tensors consumed by UnifiedPredictor.losses."""
    image, audio, words = media_from_positions(data["obs"][..., 0])
    return {**data, "image": image, "audio": audio, "words": words,
            "actions8": F.pad(data["actions"], (0, 7))}


class GRUModel(nn.Module):
    """Plain GRU next-state predictor over tokenized [obs, action, dt]."""

    name = "gru"

    def __init__(self, width: int = 32) -> None:
        super().__init__()
        self.width = width
        self.inp = nn.Linear(3, width)
        self.cell = nn.GRUCell(width, width)
        self.head = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 2))

    def predict(self, obs: Tensor, actions: Tensor, dt: Tensor) -> Tensor:
        """Return predicted next state at every timestep."""
        z = torch.cat((obs, actions, dt), -1)
        h = z.new_zeros(z.shape[0], self.width)
        outputs = []
        for t in range(z.shape[1]):
            h = self.cell(self.inp(z[:, t]), h)
            outputs.append(self.head(h))
        return torch.stack(outputs, 1)


class TransformerModel(nn.Module):
    """Plain causal Transformer next-state predictor with learned positions."""

    name = "transformer"

    def __init__(self, width: int = 32, layers: int = 2, heads: int = 4,
                 max_len: int = 64) -> None:
        super().__init__()
        self.inp = nn.Linear(3, width)
        self.position = nn.Parameter(torch.zeros(1, max_len, width))
        nn.init.normal_(self.position, std=.02)
        layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout=0,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers)
        self.head = nn.Linear(width, 2)

    def predict(self, obs: Tensor, actions: Tensor, dt: Tensor) -> Tensor:
        """Return predicted next state at every timestep using only past tokens."""
        z = torch.cat((obs, actions, dt), -1)
        t = z.shape[1]
        if t > self.position.shape[1]:
            raise ValueError("sequence too long")
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool, device=z.device), diagonal=1)
        h = self.encoder(self.inp(z) + self.position[:, :t], mask=mask)
        return self.head(h)


class NexusModel(nn.Module):
    """UnifiedPredictor adapter: position-only media streams in, next state out."""

    name = "nexus"

    def __init__(self, width: int = 32, window: int = 8) -> None:
        super().__init__()
        self.model = UnifiedPredictor(width=width, window=window)

    def loss(self, batch: dict[str, Tensor]) -> Tensor:
        """Unified multi-horizon latent + sensor objective with variance regularization."""
        parts = self.model.losses(batch["image"], batch["audio"], batch["words"],
                                  batch["actions8"], batch["times"], batch["states"])
        return parts["latent"] + parts["sensor"] + .1 * parts["variance"]

    @torch.no_grad()
    def predict(self, obs: Tensor, actions: Tensor, dt: Tensor) -> Tensor:
        """Return predicted next state at every timestep from position-only observations."""
        image, audio, words = media_from_positions(obs[..., 0])
        actions8 = F.pad(actions, (0, 7))
        times = torch.cat((dt.new_zeros(dt.shape[0], 1), dt[:, :-1, 0].cumsum(1)), 1)
        incoming = F.pad(actions8[:, :-1], (0, 0, 1, 0))
        z = self.model.encode(image, audio, words, incoming, times)
        h, _ = self.model.context(z)
        p = self.model.rollout(h, actions8[:, :, None, :], dt[:, :, None, :])[:, :, 0]
        return self.model.sensor(p)


class LinearModel:
    """Ridge next-state predictor on [1, x_t, finite-difference velocity, u_t, dt_t]."""

    name = "linear"

    def __init__(self) -> None:
        self.weight: Tensor | None = None

    @staticmethod
    def features(obs: Tensor, actions: Tensor, dt: Tensor) -> Tensor:
        b = obs.shape[0]
        zero = torch.zeros(b, 1, 1, device=obs.device, dtype=obs.dtype)
        prev_dt = torch.cat((zero, dt[:, :-1]), 1)
        dx = torch.cat((zero, obs[:, 1:] - obs[:, :-1]), 1)
        v_est = torch.where(prev_dt > 0, dx / prev_dt.clamp_min(1e-6), torch.zeros_like(dx))
        return torch.cat((torch.ones_like(obs), obs, v_est, actions, dt), -1)

    def fit(self, obs: Tensor, actions: Tensor, dt: Tensor, states: Tensor) -> None:
        f = self.features(obs, actions, dt)[:, :-1]
        a = f.reshape(-1, f.shape[-1])
        y = states[:, 1:].reshape(-1, 2)
        ridge = 1e-3 * torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
        self.weight = torch.linalg.solve(a.T @ a + ridge, a.T @ y)

    def predict(self, obs: Tensor, actions: Tensor, dt: Tensor) -> Tensor:
        if self.weight is None:
            raise ValueError("fit required")
        return self.features(obs, actions, dt) @ self.weight


def build_model(name: str, width: int) -> nn.Module:
    if name == "gru":
        return GRUModel(width)
    if name == "gru_matched":
        return GRUModel(MATCHED_GRU_WIDTH)
    if name == "transformer":
        return TransformerModel(width)
    if name == "nexus":
        return NexusModel(width)
    raise ValueError(f"unknown neural model: {name}")


def train_model(name: str, seed: int, data: dict[str, Tensor], steps: int,
                width: int, batch_size: int) -> nn.Module | LinearModel:
    """Train one named model with a fixed seed and batch generator."""
    if name == "linear":
        model = LinearModel()
        model.fit(data["obs"], data["actions"], data["dt"], data["states"])
        return model
    torch.manual_seed(seed)
    model = build_model(name, width)
    opt = torch.optim.AdamW(model.parameters(), lr=.002)
    g = torch.Generator().manual_seed(seed + 11)
    n = data["states"].shape[0]
    keys = (("image", "audio", "words", "actions8", "times", "states")
            if name == "nexus" else ("obs", "actions", "dt", "states"))
    for _ in range(steps):
        ids = torch.randint(n, (batch_size,), generator=g)
        batch = {k: data[k][ids] for k in keys}
        if name == "nexus":
            loss = model.loss(batch)
        else:
            pred = model.predict(batch["obs"], batch["actions"], batch["dt"])
            loss = F.mse_loss(pred[:, :-1], batch["states"][:, 1:])
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        if name == "nexus":
            model.model.update_teacher()
    model.eval()
    return model


def model_parameters(model: nn.Module | LinearModel) -> int:
    if isinstance(model, nn.Module):
        return sum(p.numel() for p in model.parameters())
    return int(model.weight.numel()) if model.weight is not None else 0


def next_state_metrics(model: nn.Module | LinearModel,
                       data: dict[str, Tensor]) -> dict[str, float]:
    """One-step next-state MSE overall and split into position/velocity."""
    with torch.no_grad():
        pred = model.predict(data["obs"], data["actions"], data["dt"])[:, :-1]
        diff = pred - data["states"][:, 1:]
    return {"state_mse": float(diff.square().mean()),
            "x_mse": float(diff[..., 0].square().mean()),
            "v_mse": float(diff[..., 1].square().mean())}


def _probes(length: int) -> tuple[int, ...]:
    usable = tuple(t for t in PROBES if t < length - 1)
    return usable or (max(0, length - 2),)


def action_effect(model: nn.Module | LinearModel, data: dict[str, Tensor],
                  magnitude: float = .75) -> dict[str, float]:
    """Paired intervention test: flip the probe-step action at the same history."""
    predicted, truth = [], []
    with torch.no_grad():
        for t in _probes(data["states"].shape[1]):
            plus = data["actions"].clone()
            minus = data["actions"].clone()
            plus[:, t] = magnitude
            minus[:, t] = -magnitude
            p_plus = model.predict(data["obs"], plus, data["dt"])[:, t]
            p_minus = model.predict(data["obs"], minus, data["dt"])[:, t]
            state = data["states"][:, t]
            dt = data["dt"][:, t, 0]
            args = (data["family"], data["damping"], data["gain"], data["coupling"])
            true_plus = advance(state, torch.full_like(dt, magnitude), dt, *args)
            true_minus = advance(state, torch.full_like(dt, -magnitude), dt, *args)
            predicted.append(p_plus - p_minus)
            truth.append(true_plus - true_minus)
    pred_effect = torch.cat(predicted, 0)
    true_effect = torch.cat(truth, 0)
    diff = pred_effect - true_effect
    return {"action_effect_mse": float(diff.square().mean()),
            "action_effect_mae": float(diff.abs().mean()),
            "zero_effect_mae": float(true_effect.abs().mean())}


def conformal(model: nn.Module | LinearModel, calibration: dict[str, Tensor],
              in_dist: dict[str, Tensor], out_dist: dict[str, Tensor],
              quantile: float = .9) -> dict[str, float]:
    """Split-conformal error radius from calibration worlds and ID/OOD coverage."""

    def scores(data: dict[str, Tensor]) -> Tensor:
        with torch.no_grad():
            pred = model.predict(data["obs"], data["actions"], data["dt"])[:, :-1]
        diff = pred - data["states"][:, 1:]
        return diff.square().sum(-1).sqrt().reshape(-1)

    cal = scores(calibration)
    radius = float(torch.quantile(cal, quantile, interpolation="higher"))
    return {"radius": radius,
            "coverage_id": float((scores(in_dist) <= radius).float().mean()),
            "coverage_ood": float((scores(out_dist) <= radius).float().mean())}


def closed_loop(model: nn.Module | LinearModel | None, data: dict[str, Tensor], *,
                policy: str | None = None, horizon: int = 8, dt_value: float = .8,
                grid_size: int = 9, goal: float = 0.0,
                action_cost: float = .02) -> dict[str, float]:
    """Greedy candidate control with real simulator feedback; no device execution."""
    if model is None and policy not in ("zero", "proportional", "oracle"):
        raise ValueError("supply a model or a named baseline policy")
    if model is not None and policy is not None:
        raise ValueError("supply either a model or a policy, not both")
    n = data["states"].shape[0]
    state = data["states"][:, 0].clone()
    args = (data["family"], data["damping"], data["gain"], data["coupling"])
    grid = torch.linspace(-1, 1, grid_size, device=state.device, dtype=state.dtype)
    positions = [state[:, :1]]
    history: list[Tensor] = []
    track = []
    for step in range(horizon):
        dt = torch.full((n,), dt_value, device=state.device, dtype=state.dtype)
        if model is not None:
            obs_seq = torch.stack(positions, 1)
            dt_seq = dt.new_full((n, step + 1, 1), dt_value)
            base = torch.zeros(n, step + 1, 1, device=state.device, dtype=state.dtype)
            if step:
                base[:, :step, 0] = torch.stack(history, 1)
            best_cost: Tensor | None = None
            chosen = torch.zeros_like(state[:, 0])
            with torch.no_grad():
                for u in grid:
                    actions = base.clone()
                    actions[:, step, 0] = u
                    pred = model.predict(obs_seq, actions, dt_seq)[:, step]
                    cost = (pred[:, 0] - goal).square() + action_cost * u * u
                    if best_cost is None:
                        best_cost = cost
                        chosen = torch.full_like(chosen, float(u))
                    else:
                        better = cost < best_cost
                        best_cost = torch.where(better, cost, best_cost)
                        chosen = torch.where(better, torch.full_like(chosen, float(u)), chosen)
        elif policy == "zero":
            chosen = torch.zeros_like(state[:, 0])
        elif policy == "proportional":
            chosen = (-state[:, 0]).clamp(-1, 1)
        else:  # oracle
            best_cost = None
            chosen = torch.zeros_like(state[:, 0])
            for u in grid:
                candidate = torch.full_like(state[:, 0], float(u))
                nxt = advance(state, candidate, dt, *args)
                cost = (nxt[:, 0] - goal).square() + action_cost * u * u
                if best_cost is None:
                    best_cost = cost
                    chosen = candidate
                else:
                    better = cost < best_cost
                    best_cost = torch.where(better, cost, best_cost)
                    chosen = torch.where(better, candidate, chosen)
        state = advance(state, chosen, dt, *args)
        history.append(chosen)
        positions.append(state[:, :1])
        track.append(state[:, 0].abs().mean())
    return {"mean_abs_x": float(torch.stack(track).mean()),
            "final_abs_x": float(track[-1])}


METRIC_PATHS = {
    "id.state_mse": ("id", "state_mse"), "id.x_mse": ("id", "x_mse"),
    "id.v_mse": ("id", "v_mse"), "ood.state_mse": ("ood", "state_mse"),
    "ood.x_mse": ("ood", "x_mse"), "ood.v_mse": ("ood", "v_mse"),
    "action_effect.mse": ("action_effect", "action_effect_mse"),
    "action_effect.mae": ("action_effect", "action_effect_mae"),
    "action_effect.zero_mae": ("action_effect", "zero_effect_mae"),
    "conformal.radius": ("conformal", "radius"),
    "conformal.coverage_id": ("conformal", "coverage_id"),
    "conformal.coverage_ood": ("conformal", "coverage_ood"),
    "control.mean_abs_x": ("control", "mean_abs_x"),
    "control.final_abs_x": ("control", "final_abs_x"),
    "control_regret.mean_abs_x": ("control_regret", "mean_abs_x"),
    "control_regret.final_abs_x": ("control_regret", "final_abs_x"),
}


def _nested(row: dict[str, Any], path: tuple[str, str]) -> float:
    return float(row[path[0]][path[1]])


def _mean_std(values: list[float]) -> dict[str, float]:
    t = torch.tensor(values, dtype=torch.float64)
    return {"mean": float(t.mean()),
            "std": float(t.std(unbiased=False)) if len(values) > 1 else 0.0}


def summarize(rows: list[dict[str, Any]],
              controllers: list[dict[str, Any]]) -> dict[str, Any]:
    models: dict[str, Any] = {}
    for name in MODELS:
        selected = [row for row in rows if row["model"] == name]
        models[name] = {
            key: _mean_std([_nested(row, path) for row in selected])
            for key, path in METRIC_PATHS.items()
        }
        models[name]["parameters"] = selected[0]["parameters"]
    controls: dict[str, Any] = {}
    for name in ("zero", "proportional", "oracle"):
        selected = [row for row in controllers if row["controller"] == name]
        controls[name] = {key: _mean_std([row[key] for row in selected])
                          for key in ("mean_abs_x", "final_abs_x")}
    return {"models": models, "controllers": controls}


def run(out: str | Path, *, seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
        steps: int = 200, width: int = 32, train_n: int = 256, eval_n: int = 128,
        length: int = 13, batch_size: int = 16, horizon: int = 8,
        control_n: int = 24, device: str = "cpu") -> dict[str, Any]:
    """Run the full benchmark and atomically write ``results.json`` into ``out``."""
    if (steps < 1 or width < 4 or width % 4 or train_n < 1 or eval_n < 1
            or length < 3 or batch_size < 1 or control_n < 1 or horizon < 1):
        raise ValueError("invalid benchmark configuration")
    if not seeds or any(type(seed) is not int for seed in seeds):
        raise ValueError("invalid seeds")
    if device != "cpu":
        raise ValueError("integration benchmark currently supports CPU only")
    torch.set_num_threads(1)
    target_dir = Path(out)
    target = ensure_fresh(target_dir, "results.json")
    rows: list[dict[str, Any]] = []
    controller_rows: list[dict[str, Any]] = []
    for seed in seeds:
        train = to_nexus_batch(fixture(1000 + seed, train_n, length))
        in_dist = fixture(2000 + seed, eval_n, length)
        out_dist = fixture(3000 + seed, eval_n, length, ood=True)
        calibration = fixture(4000 + seed, eval_n, length)
        control_data = fixture(5000 + seed, control_n, length)
        for name in MODELS:
            model = train_model(name, seed, train, steps, width, batch_size)
            row = {"seed": seed, "model": name, "parameters": model_parameters(model),
                   "id": next_state_metrics(model, in_dist),
                   "ood": next_state_metrics(model, out_dist),
                   "action_effect": action_effect(model, in_dist),
                   "conformal": conformal(model, calibration, in_dist, out_dist),
                   "control": closed_loop(model, control_data, horizon=horizon)}
            rows.append(row)
        for policy in ("zero", "proportional", "oracle"):
            controller_rows.append({"seed": seed, "controller": policy,
                                    **closed_loop(None, control_data, policy=policy,
                                                  horizon=horizon)})
        oracle = next(row for row in controller_rows
                      if row["seed"] == seed and row["controller"] == "oracle")
        for row in rows:
            if row["seed"] != seed:
                continue
            row["control_regret"] = {
                "mean_abs_x": row["control"]["mean_abs_x"] - oracle["mean_abs_x"],
                "final_abs_x": row["control"]["final_abs_x"] - oracle["final_abs_x"],
            }
        print(f"[integration_bench] seed {seed} done", flush=True)
    payload = {
        "config": {"seeds": list(seeds), "steps": steps, "width": width,
                   "train_n": train_n, "eval_n": eval_n, "length": length,
                   "batch_size": batch_size, "horizon": horizon, "control_n": control_n,
                   "device": device, "probes": list(PROBES)},
        "synthetic": True,
        "rows": rows,
        "controllers": controller_rows,
        "summary": summarize(rows, controller_rows),
    }
    write_json_atomic(payload, target)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--train-n", type=int, default=256)
    parser.add_argument("--eval-n", type=int, default=128)
    parser.add_argument("--length", type=int, default=13)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--horizon", type=int, default=8)
    parser.add_argument("--control-n", type=int, default=24)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    result = run(args.out, seeds=tuple(args.seeds), steps=args.steps, width=args.width,
                 train_n=args.train_n, eval_n=args.eval_n, length=args.length,
                 batch_size=args.batch_size, horizon=args.horizon,
                 control_n=args.control_n, device=args.device)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
