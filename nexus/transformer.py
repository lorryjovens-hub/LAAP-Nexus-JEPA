"""V0.5 causal predictive backbone and joint training objectives."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .objectives import var_cov


@dataclass(frozen=True)
class TransformerConfig:
    dims: tuple[int,...]=(16,12,10)
    width: int=32
    heads: int=4
    layers: int=2
    action: int=2
    max_steps: int=64
    vocab: int=128
    temporal: bool=True
    def __post_init__(self):
        if len(self.dims)<2 or min(*self.dims,self.width,self.heads,self.layers,self.action,self.max_steps,self.vocab)<1 or self.width%self.heads or self.vocab<2:
            raise ValueError('invalid model config')

class FeatureAdapter(nn.Module):
    """Explicit contract for externally computed per-time embeddings, not a pretrained model loader."""
    def __init__(self,dim,width):
        super().__init__(); self.project=nn.Sequential(nn.Linear(dim,width),nn.GELU(),nn.Linear(width,width))
    def forward(self,x): return self.project(x)

class PredictiveTransformer(nn.Module):
    def __init__(self,c):
        super().__init__(); self.c=c
        self.adapters=nn.ModuleList(FeatureAdapter(d,c.width) for d in c.dims)
        self.action=nn.Linear(c.action,c.width); self.position=nn.Parameter(torch.randn(c.max_steps,c.width)*.01)
        layer=nn.TransformerEncoderLayer(c.width,c.heads,4*c.width,dropout=0.,batch_first=True,norm_first=True,activation='gelu')
        self.temporal=nn.TransformerEncoder(layer,c.layers,enable_nested_tensor=False)
        self.predict=nn.Linear(c.width,c.width); self.logscale=nn.Linear(c.width,c.width)
        self.token=nn.Linear(c.width,c.vocab); self.inverse=nn.Sequential(nn.Linear(2*c.width,c.width),nn.GELU(),nn.Linear(c.width,c.action))

    def encode(self,views,mask):
        if len(views)!=len(self.adapters) or mask.ndim!=3 or mask.dtype!=torch.bool or mask.shape[-1]!=len(views) or not mask.any(-1).all(): raise ValueError('invalid view mask')
        if any(x.shape!=(*mask.shape[:2],d) or not torch.isfinite(x).all() for x,d in zip(views,self.c.dims)): raise ValueError('invalid features')
        z=[m(x) for m,x in zip(self.adapters,views)]; stack=torch.stack(z,-2)
        return (stack*mask.unsqueeze(-1)).sum(-2)/mask.sum(-1,keepdim=True),z

    def forward(self,z,actions):
        if z.ndim!=3 or z.shape[-1]!=self.c.width or actions.shape!=(*z.shape[:2],self.c.action) or not 1<=z.shape[1]<=self.c.max_steps: raise ValueError('invalid sequence')
        n=z.shape[1]; x=z+self.action(actions)+self.position[:n]
        # Diagonal-only attention is the parameter-matched no-history control.
        mask=torch.ones(n,n,device=z.device,dtype=torch.bool).triu(1) if self.c.temporal else ~torch.eye(n,device=z.device,dtype=torch.bool)
        h=self.temporal(x,mask=mask)
        return self.predict(h),self.logscale(h).clamp(-3,2),self.token(h)

    def losses(self,views,mask,actions,tokens):
        z,streams=self.encode(views,mask)
        if tokens.shape!=actions.shape[:2] or tokens.dtype!=torch.long or (tokens<0).any() or (tokens>=self.c.vocab).any(): raise ValueError('invalid target tokens')
        mu,logscale,logits=self(z[:,:-1],actions); target=z[:,1:].detach()
        reg=z.new_zeros(()); align=z.new_zeros(())
        for i,s in enumerate(streams):
            keep=mask[...,i]
            if keep.sum()<2: raise ValueError('each modality needs two samples for regularization')
            reg=reg+var_cov(s[keep]); align=align+F.mse_loss(s[keep],z[keep])
        return {'predict':F.mse_loss(mu,target),'probability':(.5*((mu.detach()-target)*(-logscale).exp()).square()+logscale).mean(),'token':F.cross_entropy(logits.flatten(0,1),tokens.flatten()),'inverse':F.mse_loss(self.inverse(torch.cat([z[:,:-1],z[:,1:]],-1)),actions),'regularize':reg/len(streams)+var_cov(z),'align':align/len(streams)}

class LossBalancer(nn.Module):
    """Bounded inverse-EMA scaling for positive losses; signed Gaussian NLL uses fixed weight."""
    names=('predict','token','inverse','regularize','align')
    def __init__(self,decay=.95):
        super().__init__(); self.decay=decay; self.register_buffer('ema',torch.ones(len(self.names)))
    def forward(self,losses,adaptive=True):
        v=torch.stack([losses[k] for k in self.names]); base=v.new_tensor([1.,.2,.3,1.,.5])
        if adaptive:
            if self.training:
                with torch.no_grad(): self.ema.lerp_(v.detach().clamp_min(.05),1-self.decay)
            w=(self.ema.mean()/self.ema.clamp_min(.05)).clamp(.25,4.)
        else: w=torch.ones_like(v)
        return (v*base*w).sum()+.1*losses['probability']

@torch.no_grad()
def conformal_radius(mu,logscale,target,coverage=.9):
    """Split conformal simultaneous latent-coordinate bands, one score per independent trajectory."""
    if mu.shape!=target.shape or mu.shape!=logscale.shape or mu.ndim!=3 or not 0<coverage<1: raise ValueError('invalid calibration')
    score=((target-mu).abs()*(-logscale).exp()).flatten(1).amax(1)
    n=len(score); k=int(__import__('math').ceil((n+1)*coverage))
    if k>n: raise ValueError('not enough calibration trajectories')
    return score.kthvalue(k).values

class FrozenBackbone(nn.Module):
    """Inject a caller-loaded encoder returning [B,T,D]; gradients only in the adapter.
    Model-specific preprocessing, licenses and weight loading are caller responsibilities.
    """
    def __init__(self,backbone,dim,width):
        super().__init__();self.backbone=backbone.requires_grad_(False).eval();self.adapter=FeatureAdapter(dim,width);self.dim=dim
    def train(self,mode=True):
        super().train(mode);self.backbone.eval();return self
    def forward(self,x):
        with torch.no_grad():h=self.backbone(x)
        if not isinstance(h,torch.Tensor) or h.ndim!=3 or h.shape[-1]!=self.dim:raise ValueError('backbone must return [B,T,D]')
        return self.adapter(h)
