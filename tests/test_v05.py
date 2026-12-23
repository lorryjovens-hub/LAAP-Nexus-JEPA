import pytest
import torch

from nexus.transformer import LossBalancer, PredictiveTransformer, TransformerConfig, conformal_radius
from nexus.v05 import restore, run


@pytest.mark.parametrize('temporal',[True,False])
def test_causal(temporal):
    torch.set_num_threads(1);c=TransformerConfig(temporal=temporal);m=PredictiveTransformer(c).eval();z=torch.randn(3,6,c.width);a=torch.randn(3,6,c.action);x=m(z,a)[0];z[:,3:]+=5;a[:,3:]-=3
    assert torch.allclose(x[:,:3],m(z,a)[0][:,:3],atol=1e-6)

def test_joint():
    c=TransformerConfig();m=PredictiveTransformer(c);v=tuple(torch.randn(3,5,d) for d in c.dims);mask=torch.ones(3,5,3,dtype=torch.bool);mask[0,:,0]=False
    loss=LossBalancer()(m.losses(v,mask,torch.randn(3,4,2),torch.randint(1,c.vocab,(3,4))));loss.backward()
    for a in (*m.adapters,m.temporal,m.token,m.inverse,m.predict,m.logscale):assert any(p.grad is not None and p.grad.abs().sum()>0 for p in a.parameters())
    assert torch.isfinite(loss)
    with pytest.raises(ValueError):m.encode(v,torch.zeros_like(mask))

def test_calibration():
    x=torch.zeros(10,2,3);y=x+torch.arange(10.)[:,None,None];assert conformal_radius(x,x,y,.8)==8
    with pytest.raises(ValueError):conformal_radius(x[:2],x[:2],y[:2],.9)

def test_end_to_end(tmp_path):
    r=run(tmp_path,steps=2);m,rad=restore(tmp_path/'unified.pt');assert m.c.width==32 and rad>=0 and 0<=r['trajectory_coverage']<=1

def test_frozen_backbone():
    from nexus.transformer import FrozenBackbone
    enc=torch.nn.Sequential(torch.nn.Linear(5,7),torch.nn.Dropout(.5));m=FrozenBackbone(enc,7,8).train();x=torch.randn(2,3,5);m(x).sum().backward()
    assert not enc.training and all(p.grad is None for p in enc.parameters()) and any(p.grad is not None for p in m.adapter.parameters())

def test_external_npz(tmp_path):
    import numpy as np

    from nexus.v05 import fixture, load_npz
    c=TransformerConfig();ds,tok,mask=fixture(c,9)[0];p=tmp_path/'data.npz'
    np.savez(p,**{f'obs_{i}':x.numpy() for i,x in enumerate(ds.obs)},actions=ds.actions.numpy(),next_tokens=tok.numpy(),available=mask.numpy())
    d,t,a=load_npz(p,c);assert d.state is None and torch.equal(tok,t) and torch.equal(mask,a)
