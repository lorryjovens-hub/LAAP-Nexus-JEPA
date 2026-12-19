"""End-to-end CPC synthetic demonstration, without real actuator access."""
import argparse
import json
from pathlib import Path

import numpy as np

from .cpc import Journal
from .cpc_bench import features, fit, fixture


def run(path, steps=8):
    if type(steps) is not int or not 1 <= steps <= 1000:
        raise ValueError("invalid step count")
    j = Journal(path, "synthetic-agent")
    if j.state().revision:
        raise ValueError("demo requires fresh journal; use Journal.state for read-only replay")
    w = fit(*fixture(0, 512, True), True)
    bodies = {"desktop-sim": (0., -.2), "robot-sim": (.1, .2)}
    goals = {"desktop-sim": .8, "robot-sim": -.8}
    rev = 0
    errors = []
    actions = np.linspace(-1., 1., 9)
    for t in range(1, steps + 1):
        for body, (x, prev) in bodies.items():
            rev = j.append(f"{body}-o{t}", "observation", body, {
                "source_seq": t, "latent": [x, prev]
            }, expected_revision=rev)
            z = np.tile([x, prev], (len(actions), 1))
            predictions = features(z, actions, True) @ w
            idx = int(np.argmin((predictions - goals[body])**2 + .02 * actions**2))
            a = float(actions[idx])
            proposal_id = f"{body}-p{t}"
            rev = j.append(proposal_id, "proposal", body, {
                "observation_revision": rev, "action": [a], "model_id": "linear-fixture-v1"
            }, expected_revision=rev)
            # Simulation only. Real execution must be separately authorized and
            # reconciled; a local append cannot guarantee exactly-once actuation.
            actual = x + .7 * (x - prev) + .4 * a
            errors.append(float((predictions[idx] - actual)**2))
            bodies[body] = (actual, x)
            rev = j.append(f"{body}-r{t}", "receipt", body, {
                "proposal_id": proposal_id, "status": "confirmed",
                "evidence_ref": f"synthetic:{body}:{t}"
            }, expected_revision=rev)
    for body, (x, prev) in bodies.items():
        rev = j.append(f"{body}-o{steps+1}", "observation", body, {
            "source_seq": steps+1, "latent": [x, prev]
        }, expected_revision=rev)
    recovered = Journal(path, "synthetic-agent").state()
    return {"revision": recovered.revision, "bodies": recovered.bodies,
            "confirmed": sum(p["status"] == "confirmed" for p in recovered.proposals.values()),
            "prediction_mse": float(np.mean(errors)), "simulation_only": True}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--db", required=True, type=Path)
    p.add_argument("--steps", type=int, default=8)
    args = p.parse_args()
    args.db.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(run(args.db, args.steps), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
