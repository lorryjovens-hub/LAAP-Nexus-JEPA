import pytest
import torch

from nexus.unified_predictor import UnifiedPredictor
from nexus.unified_train import fixture, run


def test_bounded_streaming():
    m=UnifiedPredictor(window=3).eval()
    z=torch.randn(2,9,64)
    full,_=m.context(z)
    a,s=m.context(z[:,:4])
    b,s=m.context(z[:,4:],s)
    torch.testing.assert_close(torch.cat((a,b),1),full)
    assert s[1].shape==(2,3,64)
    changed=z.clone();changed[:,4:]+=10
    torch.testing.assert_close(m.context(changed)[0][:,:4],full[:,:4])

def test_rollout_prefix():
    m=UnifiedPredictor()
    h=torch.randn(2,64);a=torch.randn(2,4,8);d=torch.ones(2,4,1)
    p=m.rollout(h,a,d)
    torch.testing.assert_close(p[:,:2],m.rollout(h,a[:,:2],d[:,:2]))

def test_joint_training_gradients():
    m=UnifiedPredictor()
    losses=m.losses(*fixture(1,2,5))
    sum(losses.values()).backward()
    assert all(p.grad is None for p in m.target.parameters())
    for layer in (m.media.vision,m.media.audio,m.media.text,m.media.action):
        assert layer.weight.grad.abs().sum()>0

def test_token_range():
    m=UnifiedPredictor()
    with pytest.raises(ValueError):
        m.media.words(torch.tensor([[-1,0]]))
    with pytest.raises(ValueError):
        m.media.words(torch.tensor([[0,m.media.vocab]]))
    with pytest.raises(ValueError):
        m.media.words(torch.tensor([[0.0]]))


def test_smoke(tmp_path):
    r=run(tmp_path,steps=2)
    assert r["synthetic"]
    assert (tmp_path/"model.pt").exists()
    with pytest.raises(FileExistsError):
        run(tmp_path,steps=1)
