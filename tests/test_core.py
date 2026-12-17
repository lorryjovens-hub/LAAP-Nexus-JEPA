from dataclasses import replace
import torch
import pytest
from nexus.config import Config
from nexus.data import SyntheticWorld,Trajectories
from nexus.model import Nexus
from nexus.objectives import compute,mask_views,var_cov,sliced_normal
from nexus.train import run,data_for
from nexus.eval import health

def setup_module():torch.set_num_threads(1)
def test_data(tmp_path):
    c=Config();w=SyntheticWorld(c.obs_dims,0);a=w.sample(12,4,1);b=w.sample(12,4,2);assert not torch.equal(a.actions,b.actions)
    a.save(tmp_path/'a.npz');assert torch.equal(Trajectories.load(tmp_path/'a.npz').actions,a.actions)
    with pytest.raises(ValueError):Trajectories(a.obs,a.actions[:,:2]).validate()
def test_mask_and_rollout():
    c=Config();m=Nexus(c);ds=SyntheticWorld(c.obs_dims,0).sample(3,8,1);enc=m.encode(ds.obs);z=[x[1] for x in enc];mask=mask_views((3,9,3),.99,'cpu');assert mask.any(-1).all();assert m.rollout(m.fuse(z,mask)[:,0],ds.actions).shape==(3,8,8)
    with pytest.raises(ValueError):m.fuse(z,torch.zeros(3,9,3,dtype=torch.bool))
@pytest.mark.parametrize('regularizer',['none','projector','both','sliced'])
def test_grad(regularizer):
    c=replace(Config(),target='ema',regularizer=regularizer);m=Nexus(c);ds=SyntheticWorld(c.obs_dims,0).sample(5,8,1);loss,_=compute(m,ds.obs,ds.actions);loss.backward();assert torch.isfinite(loss);assert all(p.grad is None for p in m.teacher.parameters());assert m.dynamics[0].weight.grad.abs().sum()>0
    before=next(m.teacher.parameters()).clone();next(m.views.parameters()).data.add_(1);m.update_teacher();assert not torch.equal(before,next(m.teacher.parameters()))
def test_collapse():
    z=torch.zeros(100,8);assert health(z)['effective_rank']==0;assert var_cov(z)>0;assert sliced_normal(z)>0

def test_resume(tmp_path):
    c=replace(Config(),steps=4,train_size=32,eval_size=16,batch_size=8,horizon=3,hidden=16,regularizer='sliced');run(c,tmp_path/'a');full=replace(c,steps=8);run(full,tmp_path/'b',tmp_path/'a/checkpoint.pt');run(full,tmp_path/'c');b=torch.load(tmp_path/'b/checkpoint.pt',weights_only=True);d=torch.load(tmp_path/'c/checkpoint.pt',weights_only=True);assert all(torch.equal(v,d['model'][k]) for k,v in b['model'].items())
    with pytest.raises(ValueError):run(replace(full,data_seed=9),tmp_path/'d',tmp_path/'a/checkpoint.pt')
