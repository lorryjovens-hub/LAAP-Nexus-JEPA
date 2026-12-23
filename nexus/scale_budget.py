"""Find width candidates; this is not a production architecture search."""
import argparse
import json

import torch

from .neural_bus import CognitiveJoint


def inventory(width):
    """Count parameters of a meta-device CognitiveJoint without allocating weights."""
    if width < 4 or width % 4:
        raise ValueError("width must be divisible by four")
    with torch.device("meta"):
        model = CognitiveJoint(width)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"width": width, "total": total, "trainable": trainable,
            "fp32_adam_bytes_lower_bound": 4 * total + 12 * trainable}


def budget(target):
    """Return the smallest tested width whose parameter count is near ``target``."""
    if target < 1:
        raise ValueError("positive target required")
    lo, hi = 1, 1
    while inventory(4 * hi)["total"] < target:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if inventory(4 * mid)["total"] < target:
            lo = mid + 1
        else:
            hi = mid
    candidates = [inventory(4 * w) for w in sorted({max(1, lo - 1), lo})]
    return min(candidates, key=lambda row: abs(row["total"] - target))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, nargs="+",
                        default=[30_000_000, 100_000_000, 300_000_000, 1_000_000_000])
    args = parser.parse_args()
    print(json.dumps([{"target": t, **budget(t)} for t in args.target], indent=2))
