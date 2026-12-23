"""CPU end-to-end fixture: rendered tensors -> latent training -> predictive heads -> bounded proposal.
Synthetic fixture, not real image/audio/language competence or physical execution.
"""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .cognition import TemporalCognition
from .config import Config
from .eval import fit_probe, r2, readout
from .multimodal import RawNexus
from .probability import MixtureDynamics, StochasticWorld
from .runtime import BodyCapability, propose
from .train import atomic_save


def render(state):
    # Observed media generated from simulator state; no state label enters optimization.
    q=state.tanh();grid=torch.linspace(-1,1,12);x,y=torch.meshgrid(grid,grid,indexing='ij')
    image=torch.exp(-5*((x-q[...,0,None,None]).square()+(y-q[...,1,None,None]).square()))
    image=torch.stack([image,image*(q[...,2,None,None]+1)/2,image*(q[...,3,None,None]+1)/2],2)
    time=torch.linspace(0,1,48);audio=torch.sin(6.28*(2+q[...,2,None])*time)*(q[...,3,None]+1)/2+torch.sin(6.28*(4+q[...,0,None])*time)*.3
    token=((q+1)*15).long().clamp(0,29)+1+torch.arange(4)*32
    return image,audio,token


def train_demo(steps,out):
    if steps<1:raise ValueError('positive steps required')
    torch.set_num_threads(1);torch.manual_seed(17);c=replace(Config(),hidden=32,horizon=4,batch_size=16)
    world=StochasticWorld(c.obs_dims,17);train=world.sample(128,4,18);test=world.sample(32,4,19)
    tr=render(train.state);te=render(test.state);model=RawNexus(c);head=MixtureDynamics(c.latent_dim,c.action_dim,32,2);cog=TemporalCognition(c.latent_dim,c.action_dim,32,stride=4)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    for _ in range(steps):
        ids=torch.randint(128,(16,));mask=torch.rand(16,5,3)>.2;mask[...,0]|=~mask.any(-1)
        opt.zero_grad(set_to_none=True);loss=model.objective(*(x[ids] for x in tr),mask,train.actions[ids]);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True);opt.step()
    model.eval()
    with torch.no_grad():
        z=model.encode(*tr,torch.ones(128,5,3,dtype=torch.bool))[0];q=model.encode(*te,torch.ones(32,5,3,dtype=torch.bool))[0]
    opt=torch.optim.AdamW(list(head.parameters())+list(cog.parameters()),lr=.002)
    for _ in range(steps):
        ids=torch.randint(128,(16,));a=train.actions[ids];v=z[ids];opt.zero_grad(set_to_none=True);loss=head.nll(v[:,:-1],a,v[:,1:])+cog.objective(v,a);loss.backward();torch.nn.utils.clip_grad_norm_(list(head.parameters())+list(cog.parameters()),5,error_if_nonfinite=True);opt.step()
    head.eval();cog.eval()
    with torch.no_grad():
        goal=q[0,-1];state=q[0,0];intent=cog.suggest(state,goal).clamp(-1,1);plans=torch.cat([intent[None],torch.zeros(1,4,2),torch.rand(14,4,2)*2-1],0)
        proposal=propose(head,state,goal,plans,BodyCapability('sim',(-1.,-1.),(1.,1.),4),'v0.4-synthetic',risk_weight=.2,uncertainty_limit=10.,samples=32)
        probe=fit_probe(z,train.state);pred,weights=cog.predict(q[:,0],test.actions)
        result=dict(steps=steps,train_trajectories=128,test_trajectories=32,state_r2=r2(readout(q,probe),test.state),heldout_latent_nll=float(head.nll(q[:,:-1],test.actions,q[:,1:])),coarse_latent_mse=float((pred-q[:,-1]).square().mean()),router_mean=weights.mean(0).tolist(),proposal=asdict(proposal),note='Synthetic media, uncalibrated illustrative threshold; no action executed.')
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'demo.json').write_text(json.dumps(result,indent=2,allow_nan=False));atomic_save(dict(config=asdict(c),raw=model.state_dict(),probability=head.state_dict(),cognition=cog.state_dict()),out/'demo.pt');return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--steps',type=int,default=100);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(train_demo(a.steps,a.out),indent=2))
