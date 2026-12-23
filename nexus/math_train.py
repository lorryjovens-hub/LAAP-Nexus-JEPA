import copy

import torch
from torch import nn
from torch.nn import functional as F

from .math_world import Equation, Op, step


def vector(s):
    return [float(x) for x in (s.a,s.b,s.c,s.d)]

def dataset(seed,n=512,low=-5,high=6):
    g=torch.Generator().manual_seed(seed)
    states=[Equation(*row.tolist()) for row in torch.randint(low,high,(n,4),generator=g)]
    x=torch.tensor([vector(s) for s in states])
    y=torch.tensor([[vector(step(s,a)) for a in Op] for s in states])
    return x,y

class MathJEPA(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(4,width),nn.GELU(),nn.Linear(width,width))
        self.teacher=copy.deepcopy(self.encoder).requires_grad_(False)
        self.predictor=nn.Sequential(nn.Linear(width+8,width),nn.GELU(),nn.Linear(width,width))
        self.decoder=nn.Linear(width,4)
    def forward(self,x):
        z=self.encoder(x)
        a=torch.eye(8,device=x.device,dtype=x.dtype).expand(x.shape[0],-1,-1)
        return self.predictor(torch.cat((z[:,None].expand(-1,8,-1),a),-1))
    def loss(self,x,y):
        p=self(x)
        with torch.no_grad(): target=self.teacher(y)
        return F.mse_loss(p,target)+F.smooth_l1_loss(self.decoder(p),y)+.1*F.relu(1-self.encoder(x).std(0,unbiased=False)).mean()
    @torch.no_grad()
    def ema(self):
        for q,p in zip(self.teacher.parameters(),self.encoder.parameters()): q.lerp_(p,.01)
    @torch.no_grad()
    def evaluate(self,x,y):
        p=self.decoder(self(x))
        effect=y-y[:,:1]
        return {"state_mae":float((p-y).abs().mean()),"effect_mae":float((p-p[:,:1]-effect).abs().mean()),"zero_effect_mae":float(effect.abs().mean())}

def train(steps=100,seed=0):
    if steps<1: raise ValueError("positive steps required")
    torch.manual_seed(seed)
    m=MathJEPA()
    opt=torch.optim.AdamW(p for p in m.parameters() if p.requires_grad)
    x,y=dataset(seed+1)
    for _ in range(steps):
        ids=torch.randint(len(x),(32,))
        loss=m.loss(x[ids],y[ids])
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();loss.backward();opt.step();m.ema()
    # Disjoint coefficient range, not just another random seed.
    return m,m.evaluate(*dataset(seed+2,128,6,10))
