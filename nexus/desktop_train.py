import argparse
import json
from pathlib import Path

import torch

from .artifacts import atomic_save, ensure_fresh, write_json_atomic
from .desktop_world import Action, Desktop, fixture, observe, step
from .unified_predictor import UnifiedPredictor


@torch.no_grad()
def paired_eval(m):
    prefixes=[[],[Action.OPEN],[Action.OPEN,Action.EDIT],
              [Action.OPEN,Action.EDIT,Action.CLOSE],
              [Action.OPEN,Action.EDIT,Action.SAVE]]
    errors=[];blind=[]
    for prefix in prefixes:
        s=Desktop();images=[observe(s)]
        for a in prefix:
            s=step(s,a);images.append(observe(s))
        t=len(images)
        incoming=torch.nn.functional.one_hot(torch.tensor([0]+[int(a) for a in prefix]),8).float()[None]
        z=m.encode(torch.stack(images)[None],torch.zeros(1,t,640),torch.zeros(1,t,dtype=torch.long),incoming,torch.arange(t).float()[None]*.1)
        h=m.context(z)[0][:,-1].expand(8,-1)
        candidates=torch.eye(8)[:,None,:]
        p=m.sensor(m.rollout(h,candidates,torch.full((8,1,1),.1))[:,0])
        truth=torch.tensor([[float(q.dirty),float(q.saved)] for q in (step(s,a) for a in Action)])
        errors.append(((p-p[:1])-(truth-truth[:1])).abs().mean())
        blind.append((truth-truth[:1]).abs().mean())
    return {"paired_effect_mae":float(torch.stack(errors).mean()),"zero_effect_mae":float(torch.stack(blind).mean())}

def run(out,steps=100,seed=0):
    if steps<1: raise ValueError("positive steps required")
    out=Path(out)
    ensure_fresh(out,"metrics.json")
    ensure_fresh(out,"model.pt")
    torch.set_num_threads(1);torch.manual_seed(seed)
    m=UnifiedPredictor()
    opt=torch.optim.AdamW(p for p in m.parameters() if p.requires_grad)
    train=fixture(seed+1,128);test=fixture(seed+2,64)
    for _ in range(steps):
        ids=torch.randint(128,(8,))
        parts=m.losses(*(x[ids] for x in train))
        loss=parts["latent"]+parts["sensor"]+.1*parts["variance"]
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.update_teacher()
    m.eval()
    with torch.no_grad():
        metrics={k:float(v) for k,v in m.losses(*test).items()}
        metrics.update(paired_eval(m))
    atomic_save(m.state_dict(),out/"model.pt")
    metrics.update(seed=seed,steps=steps,simulated=True)
    write_json_atomic(metrics,out/"metrics.json")
    return metrics

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=100);p.add_argument("--seed",type=int,default=0)
    a=p.parse_args();print(json.dumps(run(a.out,a.steps,a.seed),indent=2))
