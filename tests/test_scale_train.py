import pytest
from nexus.scale_train import inventory
from nexus.scale_budget import budget
from nexus.neural_bus import CognitiveJoint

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
