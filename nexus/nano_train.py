import argparse,json,os
from pathlib import Path
import torch
from .nano import NexusNano
from .unified_train import fixture as media_fixture
from .desktop_world import fixture as desktop_fixture
from .math_train import dataset

def objective(l):
    return l["latent"]+l.get("sensor",0)+l.get("symbol",0)+.2*l.get("token",0)+.1*l["variance"]+.01*l["balance"]

def run(out,steps=100,seed=0,width=64,device="cpu",resume=False):
    if steps<1 or width<4 or width%4: raise ValueError("invalid training configuration")
    torch.set_num_threads(1);torch.manual_seed(seed)
    m=NexusNano(width).to(device)
    opt=torch.optim.AdamW(p for p in m.parameters() if p.requires_grad)
    g=torch.Generator().manual_seed(seed+9)
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    path=out/"checkpoint.pt"
    config={"seed":seed,"width":width,"device":device}
    start=0
    if resume:
        state=torch.load(path,map_location="cpu",weights_only=True)
        if state["config"]!=config: raise ValueError("checkpoint configuration mismatch")
        m.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
        g.set_state(state["sampler"]);start=state["step"]
    elif path.exists():
        raise FileExistsError("use resume or a fresh output directory")
    if steps<=start: raise ValueError("steps must exceed checkpoint step")
    media=media_fixture(seed+1,64);desktop=desktop_fixture(seed+2,64)
    math=dataset(seed+3)
    def batch(data,n):
        ids=torch.randint(len(data[0]),(n,),generator=g)
        return [x[ids].to(device) for x in data]
    for _ in range(start,steps):
        opt.zero_grad()
        l1=m.media_losses(*batch(media,4));l2=m.media_losses(*batch(desktop,4));l3=m.math_losses(*batch(math,16))
        loss=(objective(l1)+objective(l2)+objective(l3))/3
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.update_teacher()
    m.eval()
    with torch.no_grad():
        metrics={}
        for name,data,fn in (("media",media_fixture(seed+4,8),m.media_losses),
                             ("desktop",desktop_fixture(seed+5,8),m.media_losses),
                             ("math_ood",dataset(seed+6,32,6,10),m.math_losses)):
            metrics[name]={k:float(v) for k,v in fn(*(x.to(device) for x in data)).items()}
    result={"config":config,"step":steps,"parameters":m.parameter_counts(),"metrics":metrics,"synthetic":True}
    encoded=json.dumps(result,indent=2,allow_nan=False)
    tmp=out/"checkpoint.tmp"
    torch.save({"config":config,"step":steps,"model":m.state_dict(),"optimizer":opt.state_dict(),"sampler":g.get_state()},tmp)
    os.replace(tmp,path)
    (out/"metrics.json").write_text(encoded)
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=100)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--width",type=int,default=64)
    p.add_argument("--device",default="cpu");p.add_argument("--resume",action="store_true")
    a=p.parse_args();print(json.dumps(run(a.out,a.steps,a.seed,a.width,a.device,a.resume),indent=2))
