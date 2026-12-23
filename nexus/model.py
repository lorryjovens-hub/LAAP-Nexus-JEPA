"""Factorized multiview encoder, masked fusion and latent dynamics."""
import copy

import torch
from torch import nn


class ViewEncoder(nn.Module):
    def __init__(self,d,c):
        super().__init__()
        self.backbone=nn.Sequential(nn.Linear(d,c.hidden),nn.GELU(),nn.Linear(c.hidden,c.hidden//2),nn.GELU())
        self.shared=nn.Linear(c.hidden//2,c.latent_dim)
        self.private=nn.Linear(c.hidden//2,c.private_dim)
        self.decoder=nn.Sequential(nn.Linear(c.latent_dim+c.private_dim,c.hidden),nn.GELU(),nn.Linear(c.hidden,d))
    def forward(self,x):
        h=self.backbone(x); return h,self.shared(h),self.private(h)

class Nexus(nn.Module):
    def __init__(self,c):
        super().__init__(); self.config=c
        self.views=nn.ModuleList(ViewEncoder(d,c) for d in c.obs_dims)
        self.teacher=copy.deepcopy(self.views) if c.target=="ema" else None
        if self.teacher is not None: self.teacher.requires_grad_(False)
        self.dynamics=nn.Sequential(nn.Linear(c.latent_dim+c.action_dim,c.hidden),nn.GELU(),nn.Linear(c.hidden,c.latent_dim))
        self.inverse=nn.Sequential(nn.Linear(2*c.latent_dim,c.hidden),nn.GELU(),nn.Linear(c.hidden,c.action_dim))
    def encode(self,obs,teacher=False):
        if len(obs)!=len(self.views): raise ValueError("view count mismatch")
        modules=self.teacher if teacher and self.teacher is not None else self.views
        return [m(x) for m,x in zip(modules,obs)]
    @staticmethod
    def fuse(shared,mask=None):
        z=torch.stack(tuple(shared),dim=-2)
        if mask is None: return z.mean(-2)
        if mask.shape!=z.shape[:-1] or not mask.any(-1).all(): raise ValueError("invalid or empty view mask")
        return (z*mask.unsqueeze(-1)).sum(-2)/mask.sum(-1,keepdim=True)
    def step(self,z,a): return self.dynamics(torch.cat([z,a],-1))
    def rollout(self,z,actions):
        out=[]
        for a in actions.unbind(-2): z=self.step(z,a); out.append(z)
        return torch.stack(out,-2)
    @torch.no_grad()
    def update_teacher(self):
        if self.teacher is not None:
            for t,s in zip(self.teacher.parameters(),self.views.parameters()): t.lerp_(s,1-self.config.ema)
