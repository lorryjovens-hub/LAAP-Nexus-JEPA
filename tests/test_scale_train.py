import pytest
import torch

from nexus.neural_bus import CognitiveJoint
from nexus.scale_budget import budget, inventory
from nexus.scale_train import run


@pytest.mark.parametrize("width",[16,32,64])
def test_inventory(width):
    m=CognitiveJoint(width)
    r=inventory(width)
    assert r["total"]==sum(p.numel() for p in m.parameters())
    assert r["trainable"]==sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert r["fp32_adam_bytes_lower_bound"]==4*r["total"]+12*r["trainable"]

def test_budget():
    for target in (30000000,100000000,300000000,1000000000):
        r=budget(target)
        assert abs(r["total"]-target)/target<.02
        print(r)
    with pytest.raises(ValueError): inventory(31)
    with pytest.raises(ValueError): budget(0)


def test_run_requires_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA"):
        run("/tmp/nexus-scale-unused", steps=1)
