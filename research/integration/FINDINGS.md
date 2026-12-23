# Integration benchmark — predictive control vs plain baselines (findings)

Protocol: `docs/integration-bench.md`. Raw per-seed rows and summary:
`research/integration/results.json` (25 rows = 5 seeds × 5 models).

## Configuration

CPU only (`torch.set_num_threads(1)`, torch 2.16.0+cpu), seeds 0–4,
training steps 300, model width 32, 192 training trajectories, 64 eval
trajectories, sequence length 11, batch 12, control horizon 6 with 16
independent trajectories per seed, probes at steps 3/6/9. AdamW lr 2e-3 for
neural models; ridge closed form for the linear baseline. All models share
the same trajectories, batch generator, seed and optimizer-step budget.

## Results (mean ± std over 5 seeds; lower is better except coverage)

| Model | Params | ID state MSE | OOD state MSE | Action-effect MSE | Conformal radius | ID coverage | OOD coverage | Control mean abs x | Control final abs x | Regret mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| linear | 10 | .0165 ± .0014 | .0984 ± .0083 | .0534 ± .0020 | .2976 ± .0113 | .9072 ± .0107 | .5275 ± .0199 | .0901 ± .0115 | .0315 ± .0036 | .0193 ± .0088 |
| gru | 7,586 | .0364 ± .0194 | .3352 ± .1347 | .0491 ± .0081 | .3874 ± .0162 | .9088 ± .0146 | .5875 ± .0288 | .1139 ± .0103 | .0373 ± .0033 | .0431 ± .0072 |
| transformer | 27,650 | .0464 ± .0323 | .5115 ± .1972 | .0334 ± .0076 | .3897 ± .0188 | .9009 ± .0125 | .5362 ± .0378 | .1328 ± .0190 | .0918 ± .0255 | .0620 ± .0126 |
| nexus (`UnifiedPredictor`) | 348,930 | .2818 ± .1181 | 1.5948 ± .5157 | .2782 ± .0455 | .9581 ± .1333 | .9025 ± .0232 | .6378 ± .0298 | .2480 ± .0549 | .2155 ± .0259 | .1772 ± .0469 |
| gru_matched | 354,146 | .0238 ± .0121 | .2304 ± .0904 | .0240 ± .0040 | .3027 ± .0554 | .9003 ± .0267 | .4781 ± .0657 | .1109 ± .0129 | .0493 ± .0126 | .0401 ± .0073 |

Controller references (mean abs x / final abs x): zero .8933 / 1.2097;
proportional .3037 / .2013; oracle (true simulator, greedy) .0708 / .0305.
Action-effect zero baseline MAE is .7120 for every model. Regret is control
mean abs x minus oracle mean abs x.

## Findings

1. **The integrated `UnifiedPredictor` stack does not earn its complexity on
   this fixture and budget.** `nexus` has 348,930 parameters yet its ID state
   MSE (.2818) is ~17× the linear baseline's (.0165), ~12× the small GRU's
   (.0364) and ~12× the capacity-matched GRU's (.0238). It is also worst on
   OOD prediction, paired action effect and closed-loop control. The result
   is not explained by parameter count: `gru_matched` with 354,146 parameters
   beats it on every predictive and control metric. It is not merely "no
   training" either: an exploratory single-seed 600-step trial (not part of
   this 5-seed run) improved seed-0 nexus ID MSE from .1762 to .1536 while
   linear stayed at .0161.

2. **Simple baselines are strong here, and that is informative.** A 10-parameter
   ridge model on `[1, x, finite-difference velocity, u, dt]` is best on ID
   and OOD prediction and second-best on control. The fixture's dynamics are
   near-linear (sine coupling .05–.2, tanh OOD), so a velocity feature is very
   informative. This is a deliberately adversarial baseline: it tells us the
   current stack cannot yet justify itself even against a modest linear model.

3. **All learned models do acquire action conditioning**, since the
   action-effect MSE (.024–.278) is far below the zero-effect MAE (.7120).
   Among small models the transformer has the best effect MSE (.0334) while
   `gru_matched` has the best overall effect and prediction; the gap between
   transformer prediction and control (final abs x .0918) suggests better
   one-step effects do not automatically give better closed-loop behavior.

4. **Conformal coverage looks nominal in-distribution but breaks OOD.** ID
   coverage is ~.90 for every model by construction, with radii from .30
   (linear/matched GRU) to .958 (nexus). OOD coverage collapses to .48–.64;
   nexus's higher OOD coverage (.6378) is bought with a ~3.2× larger radius
   and the worst point errors, so coverage alone must not be read as better
   uncertainty. Calibration splits are drawn from the training distribution
   and exchangeability is intentionally violated by OOD worlds.

5. **Closed-loop control follows prediction quality.** The oracle gets mean
   abs x .0708; linear .0901 and matched GRU .1109 are closest; small GRU
   .1139; transformer .1328; nexus .2480; proportional .3037; zero .8933.
   Nexus regret (.1772) is ~9× the linear baseline's (.0193). One-step greedy
   control with real simulator feedback is still only a weak proxy for real
   agency, but the ordering is consistent across seeds.

## Limitations and threats to validity

- Synthetic scalar worlds only; no real LAAP snapshots, media, device I/O or
  language/vision data.
- Baselines receive the exact scalar position; `nexus` receives it through
  toy media encoders (bump image, sine audio, coarse token). This biases the
  comparison in `nexus`'s favor on information, yet it still loses; the media
  path can still be harder to optimize.
- One fixed architecture/budget for `nexus` (width 32, 300 steps, lr 2e-3, no
  schedule). A carefully tuned `UnifiedPredictor` might close part of the
  gap; this run does not rule that out.
- OOD is a parameter/nonlinearity shift of the same equation family, not new
  tasks or unseen physics; only 5 seeds, no significance tests; probes are
  fixed indices.
- The oracle is a greedy one-step planner using true simulator state, not a
  global optimum; regret is a convenience metric, not a safety measure.
- No new model module was added and no real-world generalization or AGI claim
  is made. The negative result applies to this fixture, budget and protocol.

## Next steps if this line continues

Before adding more mechanisms, ablate `UnifiedPredictor` on this benchmark:
remove the EMA target, multi-horizon losses, attention cache or toy-media
encoders one at a time; compare against a parameter- and input-matched GRU.
Also try a learning-rate schedule and longer training for `nexus`. If no
configuration beats the matched GRU on ID/effect/control, retire the added
mechanisms or move to a harder observation stream (real authorized LAAP
snapshots) where they have a reason to matter. Pre-register the next protocol
before changing the fixture.

## Reproduce

    python -m pytest -q tests/test_integration_bench.py
    python -m nexus.integration_bench --out research/integration \
      --seeds 0 1 2 3 4 --steps 300 --width 32 --train-n 192 --eval-n 64 \
      --length 11 --batch-size 12 --horizon 6 --control-n 16
