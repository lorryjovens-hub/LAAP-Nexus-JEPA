"""Persistent recurrent state and parameter-matched reset ablation."""
import torch
from torch import nn
from torch.nn import functional as F


class CognitiveMemory(nn.Module):
    def __init__(self,obs=3,width=24,persistent=True):
        super().__init__();self.width=width;self.persistent=persistent;self.cell=nn.GRUCell(obs,width);self.readout=nn.Linear(width,2)
    def step(self,x,state=None):
        if x.ndim!=2:raise ValueError('expected [B,D]')
        if state is None:state=x.new_zeros(len(x),self.width)
        if state.shape!=(len(x),self.width):raise ValueError('state shape mismatch')
        h=self.cell(x,state if self.persistent else torch.zeros_like(state));return self.readout(h),h
    def forward(self,x):
        if x.ndim!=3 or x.shape[1]<1:raise ValueError('expected [B,T,D]')
        h=None;out=[]
        for t in x.unbind(1):y,h=self.step(t,h);out.append(y)
        return torch.stack(out,1),h

def fixture(n,horizon,seed):
    g=torch.Generator().manual_seed(seed);labels=torch.randint(2,(n,),generator=g);x=torch.randn(n,horizon,3,generator=g);x[:,:,0]=0;x[:,0,0]=2*labels.float()-1
    return x,labels

def experiment(seed,steps=200):
    train,y=fixture(512,10,seed+101);test,t=fixture(512,10,seed+201);long,u=fixture(512,20,seed+301);rows=[]
    for persistent in (False,True):
        torch.manual_seed(seed);m=CognitiveMemory(persistent=persistent);opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(seed+3)
        for _ in range(steps):
            idx=torch.randint(len(y),(64,),generator=g);opt.zero_grad(set_to_none=True);logits,_=m(train[idx]);loss=F.cross_entropy(logits[:,-1],y[idx]);loss.backward();opt.step()
        with torch.no_grad():rows.append({'persistent':persistent,'parameters':sum(p.numel() for p in m.parameters()),'accuracy':float((m(test)[0][:,-1].argmax(-1)==t).float().mean()),'long_accuracy':float((m(long)[0][:,-1].argmax(-1)==u).float().mean())})
    return {'seed':seed,'steps':steps,'results':rows}
