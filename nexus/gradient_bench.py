"""Matched synthetic benchmark; reports regressions instead of hiding them."""
import argparse,json
from pathlib import Path
import torch
from torch.utils.data import TensorDataset
from .continual import VerifiedMicro
from .trajectory import fixture,validate_split
from .micro_train import batches,task_objectives
from .gradient_engine import shared_parameters,backward

TASKS=("media","desktop","math","executive","snapshot","self","body")

def run(out,steps=20,width=32,depth=1,shared_depth=1,seed=0,checkpoint=None,batch_size=4):
    if steps<1 or not 1<=batch_size<=16: raise ValueError("invalid experiment configuration")
    out=Path(out)
    if (out/"metrics.json").exists(): raise FileExistsError("fresh output required")
    torch.set_num_threads(1)
    a,b=validate_split(fixture(seed+40,64),fixture(seed+41,32))
    def dataset(s,cog):
        r,snap,e,body=batches(s,len(cog[0]))
        return TensorDataset(*r.tensors[:14],*cog),snap,e,body
    train=dataset(seed,a);test=dataset(seed+100,b)
    torch.manual_seed(seed)
    initial=VerifiedMicro(width,depth,shared_depth)
    if checkpoint:
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        initial.load_state_dict(state["model"],strict=True)
    @torch.no_grad()
    def score(m):
        m.eval()
        sums=torch.zeros(len(TASKS))
        for ids in torch.arange(32).split(batch_size):
            losses,_=task_objectives(m,test,ids,"cpu")
            sums+=torch.stack(losses)*len(ids)/32
        m.train()
        return dict(zip(TASKS,sums.tolist()))
    baseline=score(initial)
    out.mkdir(parents=True,exist_ok=True)
    result={"synthetic":True,"steps":steps,"seed":seed,"before":baseline,"modes":{}}
    for mode in ("mean","pcgrad"):
        torch.manual_seed(seed)
        m=VerifiedMicro(width,depth,shared_depth)
        m.load_state_dict(initial.state_dict(),strict=True)
        params=shared_parameters(m)
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0003)
        diagnostics=[]
        for i in range(steps):
            g=torch.Generator().manual_seed(seed+1000+i)
            ids=torch.randint(64,(batch_size,),generator=g)
            losses,_=task_objectives(m,train,ids,"cpu")
            opt.zero_grad()
            diagnostics.append(backward(losses,params,mode,seed+i))
            torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
            opt.step();m.nano.update_teacher()
        after=score(m)
        change={k:after[k]-baseline[k] for k in TASKS}
        result["modes"][mode]={"after":after,"delta":change,
            "regressed_tasks":[k for k in TASKS if change[k]>1e-6],
            "mean_diagnostics":{k:sum(d[k] for d in diagnostics)/steps for k in diagnostics[0]},
            "mean_loss":sum(after.values())/len(TASKS)}
        torch.save({"model":m.state_dict(),"width":width,"depth":depth,"shared_depth":shared_depth,"steps":steps},out/(mode+".pt"))
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=20)
    p.add_argument("--width",type=int,default=32);p.add_argument("--depth",type=int,default=1)
    p.add_argument("--shared-depth",type=int,default=1);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--checkpoint");p.add_argument("--batch-size",type=int,default=4)
    a=p.parse_args();print(json.dumps(run(**vars(a)),indent=2))
