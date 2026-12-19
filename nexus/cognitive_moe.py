"""Research router: actual sparse expert dispatch, not dense masked execution."""
import torch
from torch import nn
from torch.nn import functional as F

class CognitiveMoE(nn.Module):
    def __init__(self,width=64,experts=4,threshold=.5):
        super().__init__()
        if experts<2 or not 0<=threshold<=1: raise ValueError("invalid router configuration")
        self.threshold=threshold
        # FSDP2 root group requires identical gradient participation per rank.
        self.static_gradients=False
        self.router=nn.Linear(width+2,experts)
        self.experts=nn.ModuleList(nn.Sequential(nn.Linear(width,width*2),nn.GELU(),nn.Linear(width*2,width)) for _ in range(experts))
        self.base=nn.Linear(width,width)
    def forward(self,h,surprise,demand):
        if h.ndim!=2 or surprise.shape!=(len(h),1) or demand.shape!=surprise.shape:
            raise ValueError("invalid routing inputs")
        if not all(torch.isfinite(x).all() for x in (h,surprise,demand)):
            raise ValueError("nonfinite routing inputs")
        if ((surprise<0)|(surprise>1)|(demand<0)|(demand>1)).any():
            raise ValueError("routing signals must be normalized")
        probs=self.router(torch.cat((h,surprise,demand),-1)).softmax(-1)
        weights,ids=probs.topk(2,dim=-1)
        active=torch.cat((torch.ones_like(surprise,dtype=torch.bool),(torch.maximum(surprise,demand)>=self.threshold)),1)
        # Keep probability gradients even for top-1; residual base provides fallback.
        weights=weights*active
        out=self.base(h)
        counts=[]
        for i,expert in enumerate(self.experts):
            rows,slots=torch.where((ids==i)&active)
            counts.append(len(rows))
            if len(rows):
                out=out.index_add(0,rows,expert(h[rows])*weights[rows,slots,None])
            elif self.static_gradients and torch.is_grad_enabled():
                # No expert forward: establish a zero-valued autograd edge for
                # every inactive parameter. AdamW may still decay idle experts.
                anchor=sum(p.reshape(-1)[0].float()*0 for p in expert.parameters())
                out=out+anchor.to(out.dtype)
        load=F.one_hot(ids,len(self.experts)).to(h.dtype)*active[...,None]
        frequency=load.sum((0,1))/active.sum()
        balance=len(self.experts)*(frequency.detach()*probs.mean(0)).sum()
        return out,{"balance":balance,"counts":counts,"active":active.sum(1),"probabilities":probs}

def prediction_surprise(previous_prediction,observation,scale=1.):
    """Only compare an already issued prediction with a now observed target."""
    if scale<=0 or previous_prediction.shape!=observation.shape:
        raise ValueError("invalid surprise inputs")
    error=(previous_prediction.detach()-observation.detach()).square().mean(-1,keepdim=True).sqrt()
    return error/(error+scale)
