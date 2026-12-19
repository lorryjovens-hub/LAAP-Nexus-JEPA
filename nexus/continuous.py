"""CC-JEPA research core: streaming latent state and anchored action consequences."""
import math
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from .objectives import var_cov

class ContinuousCore(nn.Module):
    def __init__(self, width=32, latent=12):
        super().__init__();self.width,self.latent=width,latent
        self.views=nn.ModuleList(nn.Sequential(nn.Linear(2,width),nn.GELU(),nn.Linear(width,latent)) for _ in range(2))
        self.memory=nn.GRUCell(latent+1,width)
        self.natural=nn.Sequential(nn.Linear(width,width),nn.GELU(),nn.Linear(width,latent))
        self.action=nn.Sequential(nn.Linear(width+1,width),nn.GELU(),nn.Linear(width,latent))
        self.readout=nn.Linear(latent,1)
    def encode(self,obs,mask):
        if obs.shape[-2:]!=(2,2) or mask.shape!=obs.shape[:-1] or mask.dtype!=torch.bool or not mask.any(-1).all() or not torch.isfinite(obs).all():raise ValueError('invalid views')
        z=torch.stack([m(obs[...,i,:]) for i,m in enumerate(self.views)],-2)
        return (z*mask.unsqueeze(-1)).sum(-2)/mask.sum(-1,keepdim=True),z
    def observe(self,obs,mask,previous_action,memory=None):
        z,_=self.encode(obs,mask)
        if z.ndim!=2 or previous_action.shape!=(len(z),1) or not torch.isfinite(previous_action).all():raise ValueError('invalid action')
        if memory is None:memory=z.new_zeros(len(z),self.width)
        if memory.shape!=(len(z),self.width) or not torch.isfinite(memory).all():raise ValueError('invalid memory')
        return self.memory(torch.cat([z,previous_action],-1),memory)
    def context(self,obs,mask,past):
        if obs.ndim!=4 or past.shape!=(len(obs),obs.shape[1]-1,1) or obs.shape[1]<1:raise ValueError('invalid sequence')
        h=None
        for t in range(obs.shape[1]):h=self.observe(obs[:,t],mask[:,t],obs.new_zeros(len(obs),1) if t==0 else past[:,t-1],h)
        return h
    def predict(self,h,a):
        if h.ndim!=2 or h.shape[-1]!=self.width or a.ndim!=3 or a.shape[0]!=len(h) or a.shape[-1]!=1 or not torch.isfinite(a).all():raise ValueError('invalid candidates')
        c=h[:,None,:].expand(-1,a.shape[1],-1)
        z=self.natural(h)[:,None,:]+self.action(torch.cat([c,a],-1))-self.action(torch.cat([c,torch.zeros_like(a)],-1))
        return z,self.readout(z)
    def losses(self,obs,mask,past,a,target_obs,target_x,paired=False):
        h=self.context(obs,mask,past);z,x=self.predict(h,a)
        target,views=self.encode(target_obs,torch.ones_like(target_obs[...,0],dtype=torch.bool))
        loss=F.mse_loss(z,target.detach())+2*F.mse_loss(x,target_x)+F.mse_loss(self.readout(target),target_x)+.3*var_cov(target)+.2*F.mse_loss(views[...,0,:],views[...,1,:])
        if paired:loss=loss+2*F.mse_loss(x[:,1:]-x[:,:1],target_x[:,1:]-target_x[:,:1])
        return loss

@dataclass(frozen=True)
class EventGate:
    threshold:float=.03
    max_interval:int=4
    def trigger(self,error,age,goal_changed=False):
        if not math.isfinite(error) or error<0 or age<0 or not math.isfinite(self.threshold) or self.threshold<0 or self.max_interval<1:raise ValueError('invalid event gate input')
        return bool(goal_changed or error>=self.threshold or age>=self.max_interval)

class StreamState:
    """Single session, monotonic frames; no authentication or device execution."""
    def __init__(self,model,model_id):
        if not isinstance(model_id,str) or not model_id:raise ValueError('missing model identity')
        self.model,self.model_id=model,model_id;self.seq=-1;self.memory=None
    @torch.no_grad()
    def ingest(self,seq,obs,mask,previous_action):
        if type(seq) is not int or seq!=self.seq+1:raise ValueError('duplicate or missing frame')
        if len(obs)!=1:raise ValueError('one session per stream')
        self.memory=self.model.observe(obs,mask,previous_action,self.memory);self.seq=seq
        return self.memory
    def snapshot(self):
        return {'model_id':self.model_id,'seq':self.seq,'memory':None if self.memory is None else self.memory.detach().clone()}
    def restore(self,snap):
        if snap['model_id']!=self.model_id or type(snap['seq']) is not int or snap['seq']< -1:raise ValueError('incompatible snapshot')
        h=snap['memory'];seq=snap['seq']
        if (seq==-1)!=(h is None) or h is not None and (h.shape!=(1,self.model.width) or not torch.isfinite(h).all()):raise ValueError('invalid snapshot')
        self.seq=seq;self.memory=None if h is None else h.detach().clone()
