"""CPU/CUDA research training; outputs proposals only, never dispatches."""
import argparse,json
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from .lctf import fixture,FEATURES,ACTIONS
from .nano import NexusNano

class LCAD(nn.Module):
    def __init__(self,width=64):
        super().__init__()
        self.nano=NexusNano(width)
        self.events=nn.Linear(FEATURES,width)
        self.policy=nn.Linear(width,len(ACTIONS))
        self.recall=nn.Linear(width,3)
    def forward(self,x):
        b,t,_=x.shape
        z=self.events(x)
        a=z.new_zeros((b,t,8))
        times=torch.arange(t,device=z.device,dtype=z.dtype).expand(b,-1)
        h,balance,budget=self.nano.routed_context(z,a,times,z.new_zeros((b,t,1)))
        return self.policy(h),self.recall(h),balance,budget

@torch.no_grad()
def evaluate(m,data):
    x,y,g=data
    p,r,_,budget=m(x)
    pred=p.argmax(-1)
    unknown=y==ACTIONS.index("reconcile")
    denied=(y[:,2]==ACTIONS.index("hold"))
    return {"policy_accuracy":float((pred==y).float().mean()),
            "goal_recall":float((r[:,-1].argmax(-1)==g[:,-1]).float().mean()),
            "unknown_reconcile":float((pred[unknown]==y[unknown]).float().mean()),
            "denied_hold":float((pred[denied,2]==y[denied,2]).float().mean()),
            "loss":float(F.cross_entropy(p.flatten(0,1),y.flatten())),
            "experts_per_event":float(budget)}

def run(out,steps=200,seed=0,width=64,device="cpu"):
    if steps<1 or width<4 or width%4: raise ValueError("invalid configuration")
    torch.set_num_threads(1);torch.manual_seed(seed)
    m=LCAD(width).to(device)
    train=tuple(x.to(device) for x in fixture(seed+1,512))
    test=tuple(x.to(device) for x in fixture(seed+2,256))
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.002)
    before=evaluate(m,test)
    for _ in range(steps):
        ids=torch.randint(512,(32,))
        x,y,g=(v[ids] for v in train)
        p,r,b,_=m(x)
        loss=F.cross_entropy(p.flatten(0,1),y.flatten())+.3*F.cross_entropy(r.flatten(0,1),g.flatten())+.01*b
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step()
    m.eval();after=evaluate(m,test)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    path=out/"lcad.pt"
    if path.exists(): raise FileExistsError(path)
    torch.save({"model":m.state_dict(),"width":width,"seed":seed,"steps":steps},path)
    result={"synthetic":True,"steps":steps,"seed":seed,"width":width,"device":device,
            "parameters":sum(p.numel() for p in m.parameters()),
            "parameters_with_gradient":sum(p.numel() for p in m.parameters() if p.grad is not None),
            "before":before,"after":after}
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=200)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--width",type=int,default=64);p.add_argument("--device",default="cpu")
    a=p.parse_args();print(json.dumps(run(a.out,a.steps,a.seed,a.width,a.device),indent=2))
