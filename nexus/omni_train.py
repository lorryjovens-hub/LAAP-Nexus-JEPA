"""Reproducible CPU training of the small OmniCPC prototype."""
import argparse
import json
from pathlib import Path
import torch
from .omni_cpc import OmniCPC


def fixture(seed,n=256,t=8):
    g=torch.Generator().manual_seed(seed)
    x=torch.rand(n,1,generator=g)*2-1
    v=torch.rand(n,1,generator=g)-.5
    a=torch.rand(n,t,1,generator=g)*2-1
    dt=.5+torch.rand(n,t,1,generator=g)*.5
    xs=[x]
    for u,d in zip(a.unbind(1),dt.unbind(1)):
        x=x+d*(.6*v+.4*u)
        v=.8*v+.1*u
        xs.append(x)
    x=torch.stack(xs,1)
    grid=torch.linspace(-2,2,8)
    image=torch.exp(-4*(grid[None,None,None,:]-x[...,None]).square())
    image=image.expand(-1,-1,8,-1).unsqueeze(2).contiguous()
    phase=torch.linspace(0,6.28,32)
    audio=torch.sin(phase[None,None,:]*(1.5+x.tanh())).unsqueeze(2)
    token=((x.squeeze(-1).tanh()+1)*15).long().clamp(0,31)
    sensor=torch.cat((x,x.square()),-1)
    available=torch.ones(n,t+1,4,dtype=torch.bool)
    return (image,audio,token,sensor,available),a,dt


@torch.no_grad()
def evaluate(m,data):
    media,a,dt=data
    parts=m.losses(media,a,dt)
    incoming=torch.nn.functional.pad(a,(0,0,1,0))
    elapsed=torch.nn.functional.pad(dt,(0,0,1,0))
    h,_=m(tuple(x[:,:-1] for x in media),incoming[:,:-1],elapsed[:,:-1])
    plus=torch.full_like(a,.75)
    minus=-plus
    p=m.sensor_head(m.predict(h,plus,dt))[...,0]
    q=m.sensor_head(m.predict(h,minus,dt))[...,0]
    effect=.6*dt[...,0]
    return {**{k:float(v) for k,v in parts.items()},
            "effect_mae":float(((p-q)-effect).abs().mean()),
            "latent_std":float(m.encoder(*media).flatten(0,1).std(0).mean()),
            "token_accuracy":float((m.text_head(m.predict(h,a,dt)).argmax(-1)
                                    ==media[2][:,1:]).float().mean())}


def run(out,steps=150,seed=0,device="cpu"):
    if steps<1:
        raise ValueError("positive steps required")
    torch.set_num_threads(1)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    train=fixture(seed+101,256);test=fixture(seed+201,128)
    test=(tuple(x.to(device) for x in test[0]),test[1].to(device),test[2].to(device))
    rows=[]
    for history,conditioned in ((True,True),(False,True),(True,False)):
        torch.manual_seed(seed)
        m=OmniCPC(history=history,conditioned=conditioned).to(device)
        opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.002)
        rng=torch.Generator().manual_seed(seed+301)
        m.train()
        for _ in range(steps):
            ids=torch.randint(256,(24,),generator=rng)
            media=tuple(x[ids].to(device) for x in train[0])
            a,dt=(x[ids].to(device) for x in train[1:])
            mask=torch.rand(media[-1].shape,generator=rng)>.15
            mask=mask.to(device)
            mask[...,3] |= ~mask.any(-1)
            media=(*media[:-1],mask)
            parts=m.losses(media,a,dt)
            loss=(parts["latent"]+.2*parts["variance"]+.2*parts["text"]
                  +.5*parts["audio"]+.5*parts["vision"]+parts["sensor"])
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
            opt.step();m.update_teacher()
        m.eval()
        metrics=evaluate(m,test)
        rows.append(dict(seed=seed,history=history,conditioned=conditioned,
                         steps=steps,synthetic=True,**metrics))
        if history and conditioned:
            tmp=out/"model.tmp"
            torch.save({"model":m.state_dict(),"width":m.width,"vocab":m.vocab,
                        "history":history,"conditioned":conditioned},tmp)
            tmp.replace(out/"model.pt")
    tmp=out/"metrics.tmp"
    tmp.write_text(json.dumps(rows,indent=2,allow_nan=False))
    tmp.replace(out/"metrics.json")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True)
    p.add_argument("--steps",type=int,default=150)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cpu")
    args=p.parse_args()
    print(json.dumps(run(args.out,args.steps,args.seed,args.device),indent=2))
