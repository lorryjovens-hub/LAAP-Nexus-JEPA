"""Trajectory contract: observations [N,T+1,D_m], actions [N,T,A].
Synthetic states are evaluation labels only, never training inputs.
"""
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Trajectories:
    obs: tuple[torch.Tensor, ...]
    actions: torch.Tensor
    state: torch.Tensor | None = None

    def validate(self):
        if self.actions.ndim != 3 or min(self.actions.shape) < 1: raise ValueError("invalid actions")
        n,t,_=self.actions.shape
        if len(self.obs)<2 or any(x.ndim!=3 or x.shape[:2]!=(n,t+1) or x.shape[-1]<1 for x in self.obs): raise ValueError("inconsistent observations")
        if self.state is not None and (self.state.ndim!=3 or self.state.shape[:2]!=(n,t+1)): raise ValueError("invalid state labels")
        for x in (*self.obs,self.actions,*(() if self.state is None else (self.state,))):
            if not x.is_floating_point() or not torch.isfinite(x).all(): raise ValueError("nonfinite or nonfloat trajectory")
        return self

    def batch(self, ids, device):
        return tuple(x[ids].to(device) for x in self.obs), self.actions[ids].to(device)

    def save(self,path):
        payload={f"obs_{i}":x.cpu().numpy() for i,x in enumerate(self.obs)}
        payload["actions"]=self.actions.cpu().numpy()
        if self.state is not None: payload["state"]=self.state.cpu().numpy()
        np.savez_compressed(path,**payload)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            keys=sorted((k for k in f.files if k.startswith("obs_")),key=lambda k:int(k[4:]))
            if keys!=[f"obs_{i}" for i in range(len(keys))]: raise ValueError("noncontiguous views")
            def get(k):
                return torch.from_numpy(np.asarray(f[k],dtype=np.float32))
            return cls(tuple(get(k) for k in keys),get("actions"),get("state") if "state" in f else None).validate()

class SyntheticWorld:
    def __init__(self, dims, seed, action_dim=2):
        g=torch.Generator().manual_seed(seed)
        self.A=torch.tensor([[.85,.15,0.,0.],[-.12,.87,0.,0.],[0.,0.,.82,.18],[0.,0.,-.15,.85]])
        self.B=torch.randn(4,action_dim,generator=g)*.3
        self.W=[torch.randn(4,d,generator=g)*.7 for d in dims]
        self.U=[torch.randn(2,d,generator=g)*.4 for d in dims]

    def sample(self,n,horizon,seed,ood=False):
        g=torch.Generator().manual_seed(seed)
        a=torch.randn(n,horizon,self.B.shape[-1],generator=g).clamp(-2,2)
        s=[torch.randn(n,4,generator=g)]
        for t in range(horizon):
            q=s[-1]@self.A.T+a[:,t]@self.B.T
            if ood: q=q+.12*torch.sin(s[-1]*2)+.15*(a[:,t]@self.B.T)
            s.append(q)
        state=torch.stack(s,1)
        obs=tuple(torch.tanh(state@w)+.35*torch.tanh(torch.randn(n,horizon+1,2,generator=g)@u)+.025*torch.randn(n,horizon+1,w.shape[-1],generator=g) for w,u in zip(self.W,self.U))
        return Trajectories(obs,a,state).validate()
