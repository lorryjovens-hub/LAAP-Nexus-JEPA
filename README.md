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
