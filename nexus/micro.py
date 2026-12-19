"""Additive shared trunk; synthetic research model, not a pretrained 100M LLM."""
import torch
from torch import nn
from .nano import NexusNano
from .cognitive_blocks import BlockNexus,CognitiveStack

class MicroCore(NexusNano):
    def __init__(self,width=64,depth=2):
        super().__init__(width)
        self.shared=CognitiveStack(width,depth)
        self.shared_gate=nn.Parameter(torch.zeros(()))
    def refine(self,h,state=None):
        y,s=self.shared(h,state)
        return h+self.shared_gate.tanh()*(y-h),s
    def context(self,z,state=None):
        old,shared=(None,None) if state is None else state
        h,old=super().context(z,old)
        h,shared=self.refine(h,shared)
        return h,(old,shared)

class MicroNexus(BlockNexus):
    def __init__(self,width=64,depth=2,shared_depth=2):
        super().__init__(width,depth)
        self.nano=MicroCore(width,shared_depth)
    def body_context(self,h):
        # A body-local single-token refinement; body GRU owns recurrent history.
        return self.nano.refine(h[:,None])[0][:,0]

def inventory(width,depth=2,shared_depth=2):
    with torch.device("meta"):
        m=MicroNexus(width,depth,shared_depth)
    total=sum(p.numel() for p in m.parameters())
    trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)
    return dict(width=width,depth=depth,shared_depth=shared_depth,total=total,trainable=trainable,
                fp32_adam_bytes_lower_bound=4*total+12*trainable)

def budget(target=100_000_000,width=512,depth=2):
    if target<1: raise ValueError("positive target required")
    base=inventory(width,depth,1)
    increment=inventory(width,depth,2)["total"]-base["total"]
    shared_depth=max(1,1+round((target-base["total"])/increment))
    result=inventory(width,depth,shared_depth)
    result["target"]=target
    result["relative_error"]=abs(result["total"]-target)/target
    return result

if __name__=="__main__":
    import argparse,json
    p=argparse.ArgumentParser()
    p.add_argument("--target",type=int,default=100_000_000)
    p.add_argument("--width",type=int,default=512)
    a=p.parse_args();print(json.dumps(budget(a.target,a.width),indent=2))
