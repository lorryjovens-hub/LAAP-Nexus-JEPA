import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from .body_world import BodyNexus,fixture
from .joint_train import data,unpack
from .fabric_train import synthetic
from .self_memory import fixture as experience_fixture

def run(out,steps=100,width=64,seed=0):
    if steps<1: raise ValueError("positive steps required")
    out=Path(out)
    if (out/"body.pt").exists(): raise FileExistsError("fresh output required")
    torch.set_num_threads(1);torch.manual_seed(seed)
    m=BodyNexus(width)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001)
    train=fixture(seed);test=fixture(seed+1,64)
    replay=data(seed+2,128);snap=synthetic(seed+3,32);exp=experience_fixture(seed+4)
    @torch.no_grad()
    def evaluate():
        o,a,b,c,y=test
        p,_=m.body_forecast(o,a,b,c)
        q,_=m.body_forecast(o,-a,b,c)
        # Forecast uses current observation and current action; earlier hypothetical
        # actions do not change observed history.
        cap=c.gather(1,b[...,None].expand(-1,-1,4))
        effect=2*a[...,:2]*cap[...,2:]
        return {"mse":float(F.mse_loss(p,y)),"effect_mae":float((p-q-effect).abs().mean()),
                "zero_effect_mae":float(effect.abs().mean()),"persistence_mse":float(F.mse_loss(o,y))}
    before=evaluate()
    for i in range(steps):
        ids=torch.randint(128,(8,))
        o,a,b,c,y=(x[ids] for x in train)
        p,_=m.body_forecast(o,a,b,c)
        ids=torch.randint(128,(4,))
        joint,_=m(*unpack(tuple(x[ids] for x in replay.tensors)))
        x,dt=snap[i%len(snap)]
        d,r,v=(x[ids] for x in exp)
        logits=m.self_logits(d,r,v)
        loss=F.mse_loss(p,y)+joint+m.snapshot_loss(x[None],dt[None])+F.binary_cross_entropy_with_logits(logits[v],r[v])
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.nano.update_teacher()
    result={"synthetic":True,"steps":steps,"before":before,"after":evaluate()}
    out.mkdir(parents=True,exist_ok=True)
    torch.save({"model":m.state_dict(),"width":width,"steps":steps},out/"body.pt")
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=100)
    p.add_argument("--width",type=int,default=64);p.add_argument("--seed",type=int,default=0)
    a=p.parse_args();print(json.dumps(run(a.out,a.steps,a.width,a.seed),indent=2))
