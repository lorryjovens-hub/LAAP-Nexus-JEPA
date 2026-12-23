# Integration benchmark — predictive control vs plain baselines

This benchmark exists to test whether the repository's integrated predictive
stack (`UnifiedPredictor`) earns its complexity against much simpler
predictors on exactly the same streams and budget. It adds no new research
model; it only adds a pre-registered protocol and baselines.

## Task

Partially observed controlled dynamical systems. Only position `x` is observed;
velocity `v` and the world parameters are hidden and must be inferred from
history. One world step is

    v' = damping * v + dt * (gain * action + force(x))
    x' = x + dt * v'

with `force = 0` (damped), `coupling * sin(2x)` (sine) or
`coupling * tanh(2x)` (tanh). Each trajectory samples its own world. Training
and in-distribution evaluation draw damped/sine worlds with
`damping ~ U[.72, .90]`, `gain ~ U[.5, .9]`, `coupling ~ U[.05, .2]` (sine),
actions in `[-1, 1]`, positions in `[-1, 1]`. OOD evaluation uses unseen tanh
worlds with `damping ~ U[.5, .7]`, `gain ~ U[.9, 1.2]`, `coupling ~ U[.15, .35]`,
wider positions `[-1.5, 1.5]` and actions `[-1.4, 1.4]`. No device I/O, real
data or pretrained weights are involved.

## Models

All models are trained on the same trajectories with the same optimizer
(AdamW, lr 2e-3), batch size, seed and number of steps. Only the neural
models are trained; the linear model is fitted once in closed form.

| Name | Input | Notes |
|---|---|---|
| `linear` | `[1, x_t, (x_t-x_{t-1})/dt_{t-1}, u_t, dt_t]` | ridge regression, 10 parameters |
| `gru` | `[x_t, u_t, dt_t]` | 32-wide GRUCell + MLP head |
| `transformer` | `[x_t, u_t, dt_t]` | 2-layer causal Transformer, width 32, learned positions |
| `nexus` | position rendered to toy media (bump image, sine audio, coarse token) | `UnifiedPredictor` width 32, multi-horizon EMA objective |
| `gru_matched` | `[x_t, u_t, dt_t]` | GRU width 224, roughly the same parameter count as `nexus` |

The baselines receive the exact position scalar while `nexus` receives it
through its synthetic media encoders. This is a deliberate conservative bias
toward `nexus`: a loss cannot be explained solely by missing observation
information, although the media path can still be lossy or harder to
optimize. `nexus` also has ~346k parameters against 7.6k (GRU) and 27.6k
(Transformer); `gru_matched` isolates whether capacity alone explains the gap.

## Metrics (pre-registered before the reported run)

- `id` / `ood`: one-step next-state MSE, split into position and velocity.
- `action_effect`: flip the probe-step action between `+.75` and `-.75` at
  the same history; compare the predicted state difference with the true
  simulator difference. Also report the zero-effect baseline MAE.
- `conformal`: split-conformal error radius at q=0.9 from a separate
  in-distribution calibration split; report empirical coverage on ID and OOD.
  Exchangeability is assumed on the calibration split and intentionally
  broken by OOD.
- `control`: greedy action over a 9-point grid `[-1, 1]` with real simulator
  feedback, cost `x^2 + 0.02 * u^2`, horizon 6. Baselines: zero action,
  proportional `clip(-x, -1, 1)`, and an oracle that knows the true world.
  `control_regret` subtracts the oracle's mean/final absolute position.

## Reproduction

    python -m pytest -q tests/test_integration_bench.py
    python -m nexus.integration_bench --out research/integration \
      --seeds 0 1 2 3 4 --steps 300 --width 32 --train-n 192 --eval-n 64 \
      --length 11 --batch-size 12 --horizon 6 --control-n 16

The committed run uses exactly those flags. Results and limitations are in
`research/integration/FINDINGS.md`.

## Limitations

All worlds are synthetic, scalar and low-dimensional; the action effect is
hand-built and almost linear; the media encoding is a toy stand-in; the
closed-loop oracle is a one-step greedy planner, not a global optimum; the
probes are fixed indices (3, 6, 9); and only five seeds are run. Results say
whether this stack helps on this fixture and budget, not whether the approach
is generally valid or ready for real LAAP loops.
