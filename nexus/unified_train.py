"""Synthetic RGB/PCM trajectory training, with held-out episodes."""
import argparse
import json
from pathlib import Path

import torch

from .artifacts import atomic_save, ensure_fresh, write_json_atomic
from .unified_predictor import UnifiedPredictor


def fixture(seed,n=64,t=9):
    g=torch.Generator().manual_seed(seed)
    a=torch.rand(n,t,8,generator=g)*2-1
    times=torch.arange(t).float().expand(n,-1)*.1
    x=torch.rand(n,generator=g)-.5
    v=torch.zeros_like(x)
    states=[]
    for i in range(t):
        states.append(torch.stack((x,v),-1))
        v=.8*v+.2*a[:,i,0]
        x=x+.1*v
    s=torch.stack(states,1)
    grid=torch.linspace(-1,1,32)
    im=torch.exp(-10*(grid-s[...,0,None]).square())[:,:,None,None,:].expand(-1,-1,3,32,-1).contiguous()
    audio=torch.sin(torch.linspace(0,6.28,640)*(2+s[...,0,None]))
    words=((s[...,0].tanh()+1)*15).long()
    return im,audio,words,a,times,s

def run(out,steps=100,seed=0):
    if steps<1: raise ValueError("positive steps required")
    out=Path(out)
    ensure_fresh(out,"metrics.json")
    ensure_fresh(out,"model.pt")
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    m=UnifiedPredictor()
    opt=torch.optim.AdamW(p for p in m.parameters() if p.requires_grad)
    train=fixture(seed+1);test=fixture(seed+2,32)
    for _ in range(steps):
        ids=torch.randint(64,(8,))
        parts=m.losses(*(x[ids] for x in train))
        loss=parts["latent"]+parts["sensor"]+.1*parts["variance"]
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.update_teacher()
    m.eval()
    with torch.no_grad():
        metrics={k:float(v) for k,v in m.losses(*test).items()}
    atomic_save(m.state_dict(),out/"model.pt")
    result=dict(metrics,steps=steps,seed=seed,synthetic=True)
    write_json_atomic(result,out/"metrics.json")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=100);p.add_argument("--seed",type=int,default=0)
    a=p.parse_args();print(json.dumps(run(a.out,a.steps,a.seed),indent=2))
