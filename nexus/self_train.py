import argparse,json
from pathlib import Path
import torch
from torch import nn
from .fabric import FabricModel
from .fabric_train import synthetic
from .self_memory import SelfMemory,fixture,evaluate
from .joint_train import data,unpack

class SelfNexus(FabricModel):
    def __init__(self,width=64):
        super().__init__(width)
        self.experience=SelfMemory(width)
        # Shared cognitive bus receives the causal probability estimate.
        self.experience_input=nn.Linear(1,width)
        self.capability=nn.Linear(width,1)
    def self_logits(self,d,y,v):
        p=self.experience(d,y,v)
        h,_=self.nano.context(self.experience_input(p.unsqueeze(-1)))
        s,_,_=self.bus(h)
        return p+self.capability(s).squeeze(-1)

def run(out,steps=100,width=64,seed=0):
    if steps<1: raise ValueError("positive steps required")
    out=Path(out)
    if (out/"self.pt").exists(): raise FileExistsError("fresh output required")
    torch.set_num_threads(1);torch.manual_seed(seed)
    m=SelfNexus(width)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001)
    train=fixture(seed,256);test=fixture(seed+1,128)
    replay=data(seed+2,128);snap=synthetic(seed+3,32)
    def score():
        m.eval()
        with torch.no_grad():
            d,y,v=test
            p=m.self_logits(d,y,v).sigmoid()[v];target=y[v]
            ece=sum(float(mask.float().mean()*(p[mask].mean()-target[mask].mean()).abs()) for i in range(10) if (mask:=(p>=i/10)&(p<(i+1)/10 if i<9 else p<=1)).any())
            r={"brier":float((p-target).square().mean()),"ece":ece,"constant_half_brier":.25}
        m.train()
        return r
    before=score()
    for i in range(steps):
        ids=torch.randint(256,(8,))
        d,y,v=(x[ids] for x in train)
        p=m.self_logits(d,y,v)
        loss=nn.functional.binary_cross_entropy_with_logits(p[v],y[v])
        ids=torch.randint(128,(4,))
        joint,_=m(*unpack(tuple(x[ids] for x in replay.tensors)))
        x,dt=snap[i%len(snap)]
        total=loss+joint+m.snapshot_loss(x[None],dt[None])
        if not torch.isfinite(total): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.nano.update_teacher()
    result={"synthetic":True,"steps":steps,"before":before,"after":score()}
    out.mkdir(parents=True,exist_ok=True)
    torch.save({"model":m.state_dict(),"width":width,"steps":steps},out/"self.pt")
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=100)
    p.add_argument("--width",type=int,default=64);p.add_argument("--seed",type=int,default=0)
    a=p.parse_args();print(json.dumps(run(a.out,a.steps,a.width,a.seed),indent=2))
