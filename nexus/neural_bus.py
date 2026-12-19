"""Learned cognitive state is advisory; never grants permissions."""
import torch
from torch import nn
from torch.nn import functional as F
from .lcad_train import LCAD
from .nano_train import objective
from .lctf import ACTIONS

STATE_FIELDS=("progress","approval_granted","approval_denied","terminal_receipt")

def state_targets(x):
    # LCTF one-hot layout: phase, goal, approval, receipt.
    return torch.stack((x[...,0:4].argmax(-1)/3.,
                        x[...,10],x[...,11],x[...,13]+x[...,14]),-1)

class NeuralBus(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.cell=nn.GRUCell(width,width)
        self.gate=nn.Linear(2*width,width)
        self.readout=nn.Linear(width,len(STATE_FIELDS))
    def forward(self,h,state=None):
        if h.ndim!=3 or h.shape[1]==0: raise ValueError("nonempty sequence required")
        s=h.new_zeros((len(h),h.shape[-1])) if state is None else state
        if s.shape!=(len(h),h.shape[-1]): raise ValueError("invalid bus state")
        out=[]
        for v in h.unbind(1):
            candidate=self.cell(v,s)
            gate=self.gate(torch.cat((v,s),-1)).sigmoid()
            s=s+gate*(candidate-s)
            out.append(s)
        states=torch.stack(out,1)
        return states,self.readout(states),s

class CognitiveJoint(LCAD):
    def __init__(self,width=64):
        super().__init__(width)
        self.bus=NeuralBus(width)

    def cognitive(self,x):
        b,t,_=x.shape
        z=self.events(x)
        a=z.new_zeros((b,t,8))
        times=torch.arange(t,device=z.device,dtype=z.dtype).expand(b,-1)
        h,balance,budget=self.nano.routed_context(z,a,times,z.new_zeros((b,t,1)))
        s,readout,_=self.bus(h)
        return self.policy(h+s),self.recall(s),readout,balance,budget

    def task_losses(self,media,desktop,math,cognition):
        x,y,g=cognition
        p,r,s,b,budget=self.cognitive(x)
        policy=F.cross_entropy(p.flatten(0,1),y.flatten())
        recall=F.cross_entropy(r.flatten(0,1),g.flatten())
        state=F.binary_cross_entropy_with_logits(s,state_targets(x))
        cog=policy+.3*recall+.5*state+.01*b
        a=objective(self.nano.media_losses(*media))
        d=objective(self.nano.media_losses(*desktop))
        m=objective(self.nano.math_losses(*math))
        return (a,d,m,cog),{"media":a.detach(),"desktop":d.detach(),"math":m.detach(),
                     "policy":policy.detach(),"recall":recall.detach(),"bus":state.detach(),
                     "accuracy":(p.argmax(-1)==y).float().mean().detach(),
                     "budget":budget.detach()}

    def forward(self,media,desktop,math,cognition):
        losses,metrics=self.task_losses(media,desktop,math,cognition)
        return sum(losses)/4,metrics
