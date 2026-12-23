"""Frozen-latent stochastic dynamics: diagonal Gaussian mixture, sampled rollouts."""
import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .bridge import fit
from .config import Config
from .data import SyntheticWorld, Trajectories
from .eval import fit_probe, readout


class MixtureDynamics(nn.Module):
    def __init__(self, latent, action, hidden=64, components=2):
        super().__init__()
        if min(latent,action,hidden,components)<1: raise ValueError('invalid dimensions')
        self.latent, self.components = latent, components
        self.net=nn.Sequential(nn.Linear(latent+action,hidden),nn.GELU(),nn.Linear(hidden,components*(2*latent+1)))

    def forward(self,z,a):
        raw=self.net(torch.cat([z,a],-1)).reshape(*z.shape[:-1],self.components,2*self.latent+1)
        logits=raw[...,0]; mean=raw[...,1:1+self.latent]; scale=F.softplus(raw[...,1+self.latent:]).clamp(.03,5.)
        return logits,mean,scale

    def nll(self,z,a,target):
        logits,mean,scale=self(z,a)
        logp=(-.5*((target.unsqueeze(-2)-mean)/scale).square()-scale.log()-.5*math.log(2*math.pi)).sum(-1)
        return -torch.logsumexp(logits.log_softmax(-1)+logp,-1).mean()

    def sample(self,z,a,generator=None):
        logits,mean,scale=self(z,a)
        idx=torch.multinomial(logits.softmax(-1).reshape(-1,self.components),1,generator=generator).reshape(*z.shape[:-1],1,1).expand(*z.shape[:-1],1,self.latent)
        mu=mean.gather(-2,idx).squeeze(-2); sd=scale.gather(-2,idx).squeeze(-2)
        return mu+sd*torch.randn(mu.shape,device=mu.device,dtype=mu.dtype,generator=generator)

    def rollout(self,z,actions,samples=64,generator=None):
        # [B,D], [B,T,A] -> [B,S,T,D]
        if samples<2 or z.ndim!=2 or actions.ndim!=3 or len(z)!=len(actions) or actions.shape[1]<1: raise ValueError('invalid rollout')
        state=z[:,None,:].expand(-1,samples,-1); out=[]
        for a in actions.unbind(1):
            state=self.sample(state,a[:,None,:].expand(-1,samples,-1),generator);out.append(state)
        return torch.stack(out,2)

class StochasticWorld(SyntheticWorld):
    """Hidden random sign changes dynamics; observations retain sensor nuisance."""
    def sample(self,n,horizon,seed,ood=False):
        g=torch.Generator().manual_seed(seed); a=torch.randn(n,horizon,self.B.shape[-1],generator=g).clamp(-2,2)
        states=[torch.randn(n,4,generator=g)]; direction=torch.tensor([.65,-.45,.25,.35])
        for t in range(horizon):
            sign=(torch.randint(0,2,(n,1),generator=g)*2-1).float()
            q=states[-1]@self.A.T+a[:,t]@self.B.T+sign*direction*(1.35 if ood else 1.)
            states.append(q)
        s=torch.stack(states,1)
        obs=tuple(torch.tanh(s@w)+.35*torch.tanh(torch.randn(n,horizon+1,2,generator=g)@u)+.025*torch.randn(n,horizon+1,w.shape[-1],generator=g) for w,u in zip(self.W,self.U))
        return Trajectories(obs,a,s).validate()

@torch.no_grad()
def encode(m,ds):
    return m.fuse([v[1] for v in m.encode(ds.obs)])

@torch.no_grad()
def score(head,z,a,target,state,probe,scale,seed):
    gen=torch.Generator().manual_seed(seed); samples=readout(head.rollout(z[:,0],a,64,gen),probe)
    truth=state[:,1:]; normalized=samples/scale; y=truth/scale
    # Energy score using independent paired samples rather than all O(S^2) pairs.
    energy=(normalized-y[:,None]).norm(dim=-1).mean(1)-.5*(normalized[:,::2]-normalized[:,1::2]).norm(dim=-1).mean(1)
    lo,hi=samples.quantile(.05,dim=1),samples.quantile(.95,dim=1)
    return dict(nll=float(head.nll(z[:,:-1],a,target)),energy=energy.mean(0).tolist(),coverage90=((truth>=lo)&(truth<=hi)).float().mean((0,2)).tolist(),width90=((hi-lo)/scale).mean((0,2)).tolist())

def experiment(c,head_steps):
    world=StochasticWorld(c.obs_dims,c.data_seed,c.action_dim)
    train=world.sample(c.train_size,c.horizon,c.data_seed+1);test=world.sample(c.eval_size,c.horizon,c.data_seed+2);ood=world.sample(c.eval_size,c.horizon,c.data_seed+3,True)
    model=fit(c,'shared',train).requires_grad_(False); z=encode(model,train); probe=fit_probe(z,train.state);scale=train.state.reshape(-1,4).std(0).clamp_min(.01)
    result=[]
    for k in (1,2):
        torch.manual_seed(c.seed+200); head=MixtureDynamics(c.latent_dim,c.action_dim,c.hidden,k);opt=torch.optim.AdamW(head.parameters(),lr=c.lr);rng=torch.Generator().manual_seed(c.seed+300)
        for _ in range(head_steps):
            ids=torch.randint(len(z),(c.batch_size,),generator=rng);opt.zero_grad(set_to_none=True);loss=head.nll(z[ids,:-1],train.actions[ids],z[ids,1:]);loss.backward();torch.nn.utils.clip_grad_norm_(head.parameters(),5,error_if_nonfinite=True);opt.step()
        row=dict(components=k,seed=c.seed,world=c.data_seed,encoder_steps=c.steps,head_steps=head_steps,parameters=sum(p.numel() for p in head.parameters()))
        for name,ds in [('id',test),('ood',ood)]:
            q=encode(model,ds);row[name]=score(head,q,ds.actions,q[:,1:],ds.state,probe,scale,c.seed+400)
        result.append(row)
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=180);p.add_argument('--head-steps',type=int,default=300);p.add_argument('--seeds',type=int,nargs='+',default=[0,1]);p.add_argument('--worlds',type=int,nargs='+',default=[2026,2027]);a=p.parse_args();torch.set_num_threads(1)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for w in a.worlds:
        for s in a.seeds:
            rows+=experiment(replace(Config(),steps=a.steps,seed=s,data_seed=w),a.head_steps)
            tmp=out/'probability.tmp';tmp.write_text(json.dumps(rows,indent=2,allow_nan=False));tmp.replace(out/'probability.json');print(w,s,[(r['components'],round(r['id']['energy'][-1],3)) for r in rows[-2:]],flush=True)
if __name__=='__main__':main()
