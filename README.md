# LAAP Nexus-JEPA

Independent predictive cognitive foundation model research.

## V0.3 — RDO-JEPA
Install with Python 3.10+ and run:

    pip install -e '.[dev]'
    python -m pytest -q
    python -m nexus.cli train --steps 300 --out runs/base
    python -m nexus.rdo --out runs/rdo-v03 --steps 180

Four variants compare a shared state with a learned representation/dynamics bridge, gradient detachment, and adaptive variance gating. All split variants have equal parameter counts. Synthetic state labels are evaluation-only. V0.2 training supports optimizer checkpoint resume. V0.3 caches completed experiments and restarts incomplete individual runs.

The split-space bridge is a negative result under the current protocol. Keep the shared model as the reference. No claim of official SADL/SIGReg reproduction, real multimodal training, or AGI. See research/v0.3/FINDINGS.md.

This public repository must contain no credentials, private data, or unlicensed model weights.

## V0.4 — Predictive cognitive engine

See [architecture](docs/v0.4-architecture.md) and [research results](research/v0.4/FINDINGS.md).

    python -m nexus.bridge --out runs/bridge
    python -m nexus.probability --out runs/probability
    python -m nexus.demo --steps 100 --out runs/demo

V0.4 provides trainable RGB/waveform/token adapters, residual bridge ablations, Gaussian mixture rollouts, temporal expert/intent heads, proposal-only runtime and consent-gated metadata receipts. These are synthetic CPU research components; no real device execution, native foundation model, or production safety claim.

## V0.5 — Predictive Transformer

    python -m nexus.v05 --out runs/v05 --steps 180
    python -m nexus.v05 --out runs/control --no-history --fixed

See [architecture and NPZ contract](docs/v0.5-architecture.md) and [results](research/v0.5/FINDINGS.md). Joint causal latent prediction, next-state discrete labels, inverse action, adaptive loss scaling and split conformal calibration; no pretrained weights bundled.

## V0.6 — Cognitive memory and mathematical goal-value research

    python -m nexus.v06 --out runs/v06
    python -m nexus.v05 --fixed --surgery --out runs/surgery
    python -m nexus.mug /path/to/local/catalog.json --out runs/mug-candidates.json

See [architecture](docs/v0.6-architecture.md) and [findings](research/v0.6/FINDINGS.md). Synthetic memory and exact arithmetic search, fixed-order gradient surgery, candidate-only MUG manifest. No real Lean trace training, private data export or unified AGI claim.

## V0.7 — Mathematical mechanism compiler

    python -m nexus.v07 --out runs/v07

See [architecture](docs/v0.7-architecture.md) and [findings](research/v0.7/FINDINGS.md). Explicit finite operator IR, locally checked cost-partitioned A* certificates, signed-permutation sensor calibration, candidate proof dependency DAG validation. These are classical mathematical mechanisms in a synthetic research fixture, not new mathematical theorems, formal Lean proof audits or general cross-body control.

## V0.8 — Memory-conditioned neural-symbolic dynamics

    python -m nexus.v08 --out runs/v08

See [architecture](docs/v0.8-architecture.md) and [findings](research/v0.8/FINDINGS.md). Joint Transformer/GRU free-rollout prediction with known operator residual ablations and a strict external replay boundary; synthetic observations only, no actual Lean proof verification.

## V0.9 — Bounded mathematical operator discovery

    python -m nexus.v09 --out runs/v09

See [architecture](docs/v0.9-architecture.md) and [findings](research/v0.9/FINDINGS.md). Finite polynomial operator search, independent validation selection, exact sufficient interval certificates; synthetic scalar dynamics only. No pretrained weights, real Lean traces or autonomous production updates.

## V0.10 — Continuous predictive cognition (CPC)

    python -m pytest -q tests/test_cpc.py
    python -m nexus.cpc_bench --out runs/cpc-bench
    python -m nexus.cpc_demo --db runs/cpc-demo/state.db --steps 8

See [architecture](docs/v0.10-architecture.md). Durable per-agent event replay, per-body observation tracking, idempotent retries, stale-state protection, unknown receipt reconciliation and a paired action-intervention benchmark. The demo is synthetic and proposal-only; it neither controls a real device nor trains a visual JEPA. Existing V0.9 research stays intact.

## V0.11 — Omni CPC joint training prototype

    python -m pytest -q tests/test_omni_cpc.py
    python -m nexus.omni_train --out runs/omni --steps 150 --seed 0

See [architecture and training plan](docs/v0.11-omni-training.md). Joint synthetic image, waveform, token and sensor encoders; causal recurrent state; EMA latent target; action-conditioned dynamics; modality heads and history/action ablations. No pretrained foundation model or real device/media integration yet.

## V0.12–V0.17 research slices

Native media, bounded predictive transformer, abstract desktop dynamics, exact affine math dynamics, sparse cognitive routing and Nexus Nano joint training. See `docs/v0.12-native-media.md` through `docs/v0.17-nano.md`. V0.17 shares recurrent, attention, sparse experts and transition weights across synthetic media, desktop and math. Run `python -m nexus.nano_train --out runs/nano --steps 100`. These are research prototypes, not a pretrained foundation model.
