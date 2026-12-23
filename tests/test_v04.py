from dataclasses import replace

import pytest
import torch

from nexus.bridge import VARIANTS, Bridge, loss_for
from nexus.config import Config
from nexus.data import SyntheticWorld
from nexus.multimodal import RawNexus
from nexus.probability import MixtureDynamics, StochasticWorld
from nexus.runtime import BodyCapability, ExperienceReceipt, propose


@pytest.mark.parametrize('kind',VARIANTS)
def test_bridge(kind):
    torch.set_num_threads(1); c=replace(Config(),hidden=16);m=Bridge(c,kind);z=torch.randn(4,c.latent_dim)
    if kind.startswith('residual'):assert torch.equal(z,m.dynamics_state(z))
    ds=SyntheticWorld(c.obs_dims,1).sample(4,3,2);loss,_=loss_for(m,ds.obs,ds.actions);loss.backward();assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())

def test_probability():
    h=MixtureDynamics(8,2,16,2); z=torch.randn(3,8);a=torch.randn(3,4,2);q=torch.randn(3,8)
    loss=h.nll(z,a[:,0],q);loss.backward();assert torch.isfinite(loss)
    x=h.rollout(z,a,8,torch.Generator().manual_seed(4));y=h.rollout(z,a,8,torch.Generator().manual_seed(4));assert x.shape==(3,8,4,8) and torch.equal(x,y)
    w=StochasticWorld((16,12,10),1);assert torch.equal(w.sample(3,4,2).state,w.sample(3,4,2).state)

def test_raw_gradients():
    m=RawNexus(replace(Config(),hidden=16));v=torch.rand(3,4,3,16,16);a=torch.randn(3,4,32);t=torch.randint(1,512,(3,4,5));mask=torch.ones(3,4,3,dtype=torch.bool);mask[0,:,1]=False
    loss=m.objective(v,a,t,mask,torch.randn(3,3,2));loss.backward();assert torch.isfinite(loss)
    for module in (m.vision,m.audio,m.text):assert next(module.parameters()).grad.abs().sum()>0
    with pytest.raises(ValueError):m.encode(v,a,t,torch.zeros_like(mask))

def test_runtime(tmp_path):
    h=MixtureDynamics(8,2,16,2);cap=BodyCapability('sim',(-1.,-1.),(1.,1.),4);plans=torch.zeros(3,3,2);plans[0]=2
    r=propose(h,torch.zeros(8),torch.ones(8),plans,cap,'fixture',risk_weight=.1,uncertainty_limit=1e6,samples=8);assert r.status=='proposed' and r.candidate_index in (1,2)
    r=propose(h,torch.zeros(8),torch.ones(8),plans+3,cap,'fixture',risk_weight=.1,uncertainty_limit=1e6,samples=8);assert r.status=='abstain'
    r=propose(h,torch.zeros(8),torch.ones(8),plans,cap,'fixture',risk_weight=.1,uncertainty_limit=0.,samples=8);assert r.status=='abstain'
    x=ExperienceReceipt('t','fixture','sim','model-research','a'*64,True,'synthetic','internal');x.append(tmp_path/'receipts.jsonl');assert 'synthetic' in (tmp_path/'receipts.jsonl').read_text()
    with pytest.raises(PermissionError):replace(x,consent_scope='none').append(tmp_path/'receipts.jsonl')

def test_cognition_and_demo(tmp_path):
    from nexus.cognition import TemporalCognition
    from nexus.demo import train_demo
    c=TemporalCognition(8,2,16,stride=3);z=torch.randn(4,6,8);a=torch.randn(4,5,2);loss=c.objective(z,a);loss.backward();assert torch.isfinite(loss)
    assert c.suggest(z[:,0],z[:,-1]).shape==(4,3,2)
    r=train_demo(2,tmp_path);assert (tmp_path/'demo.pt').exists() and r['proposal']['status'] in ('proposed','abstain')
