import pytest
from nexus.scale_train import inventory
from nexus.neural_bus import CognitiveJoint

def test_inventory():
    m=CognitiveJoint(32)
    r=inventory(32)
    assert r["total"]==sum(p.numel() for p in m.parameters())
    assert r["trainable"]==sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert inventory(1024)["total"]>r["total"]

def test_invalid_width():
    with pytest.raises(ValueError): inventory(31)
