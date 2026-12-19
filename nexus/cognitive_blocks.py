import torch
from torch import nn
from .body_world import BodyNexus

class CognitiveBlock(nn.Module):
    def __init__(self,width,heads=4,window=16):
        super().__init__()
        if width%heads or window<1: raise ValueError("invalid block configuration")
        self.window=window
        self.norm=nn.LayerNorm(width)
        self.attention=nn.MultiheadAttention(width,heads,batch_first=True,dropout=0.)
        self.memory=nn.GRUCell(width,width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,4*width),nn.GELU(),nn.Linear(4*width,width))
    def forward(self,x,state=None):
        b,t,w=x.shape
        if t<1: raise ValueError("empty sequence")
        h,cache=(x.new_zeros(b,w),x.new_zeros(b,0,w)) if state is None else state
        out=[]
        for v in x.unbind(1):
            z=self.norm(v)
            cache=torch.cat((cache,z[:,None]),1)[:,-self.window:]
            a=self.attention(z[:,None],cache,cache,need_weights=False)[0][:,0]
            h=self.memory(z+a,h)
            y=v+a+h
            out.append(y+self.ff(y))
        return torch.stack(out,1),(h,cache)

class CognitiveStack(nn.Module):
    def __init__(self,width,depth=4,window=16):
        super().__init__()
        if depth<1: raise ValueError("positive depth required")
        self.blocks=nn.ModuleList(CognitiveBlock(width,window=window) for _ in range(depth))
    def forward(self,x,state=None):
        states=[None]*len(self.blocks) if state is None else state
        if len(states)!=len(self.blocks): raise ValueError("invalid stack state")
        updated=[]
        for block,s in zip(self.blocks,states):
            x,s=block(x,s)
            updated.append(s)
        return x,tuple(updated)

class BlockNexus(BodyNexus):
    def __init__(self,width=64,depth=4):
        super().__init__(width)
        self.blocks=CognitiveStack(width,depth)
        self.block_head=nn.Linear(width,27)
    def forecast(self,x,dt):
        z=self.snapshot_encoder(torch.cat((x,dt.log1p().unsqueeze(-1)),-1))
        h,_=self.nano.context(z)
        h,_=self.blocks(h)
        s,_,_=self.bus(h)
        return self.snapshot_head(s)+self.block_head(s)
