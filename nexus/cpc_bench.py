"""Synthetic action intervention benchmark for CPC; not a trained visual JEPA.

A partially observed dynamical system with hidden velocity. Compare equal
feature history, action-blind and action-conditioned linear predictors on
held-out paired interventions. No device I/O or real user data.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def fixture(seed, n, varied):
    rng = np.random.default_rng(seed)
    x, v = rng.uniform(-1, 1, (2, n))
    prev = x - v
    a = rng.uniform(-1, 1, n) if varied else np.clip(-x, -1, 1)
    # Context has two observations; velocity is not directly observed.
    z = np.column_stack((x, prev))
    y = x + .7 * v + .4 * a
    return z, a, y


def features(z, a, conditioned):
    a = np.asarray(a)
    return np.column_stack((np.ones(len(z)), z, a if conditioned else np.zeros(len(z))))


def fit(z, a, y, conditioned):
    return np.linalg.lstsq(features(z, a, conditioned), y, rcond=None)[0]


def evaluate(seed):
    # Train on either confounded expert-like actions or independently sampled
    # interventions. Held-out paired +/- actions share the same initial state.
    z, _, _ = fixture(seed + 100, 512, True)
    x, prev = z.T
    v = x - prev
    a = np.full(len(z), .75)
    plus, minus = x + .7 * v + .4 * a, x + .7 * v - .4 * a
    rows = []
    for varied in (False, True):
        train = fixture(seed, 512, varied)
        for conditioned in (False, True):
            w = fit(*train, conditioned)
            p = features(z, a, conditioned) @ w
            m = features(z, -a, conditioned) @ w
            rows.append({
                "seed": seed, "varied_actions": varied, "conditioned": conditioned,
                "action_coefficient": float(w[-1]),
                "paired_mse": float(np.mean(((p-plus)**2 + (m-minus)**2)/2)),
                "effect_mae": float(np.mean(np.abs((p-m)-(plus-minus)))),
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [row for seed in args.seeds for row in evaluate(seed)]
    target = args.out / "results.json"
    tmp = args.out / "results.tmp"
    tmp.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(target)
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
