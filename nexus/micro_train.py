import argparse,json
from pathlib import Path
import torch
from torch.nn import functional as F
from .micro import MicroNexus,budget,inventory
from .migrate import inherit
from .joint_train import data,unpack
from .fabric_train import synthetic
from .self_memory import fixture as experience_fixture
from .body_world import fixture as body_fixture

def batches(seed,n):
    return data(seed,n),synthetic(seed+1,n),experience_fixture(seed+2,n),body_fixture(seed+3,n)

def task_objectives(m,sets,ids,device,math_batch=None):
    replay,snap,exp,body=sets
    def select(values):
        return tuple(x[ids].to(device) for x in values)
    media,desktop,math,cognition=unpack(select(replay.tensors))
    if math_batch is not None: math=tuple(v.to(device) for v in math_batch)
    core,details=m.task_losses(media,desktop,math,cognition)
    x,dt=(v.to(device) for v in (torch.stack([snap[i][0] for i in ids]),torch.stack([snap[i][1] for i in ids])))
    d,y,v=select(exp)
    p=m.self_logits(d,y,v)
    o,a,b,c,target=select(body)
    pred,_=m.body_forecast(o,a,b,c)
    snapshot=m.snapshot_loss(x,dt)
    capability=F.binary_cross_entropy_with_logits(p[v],y[v])
    physical=F.mse_loss(pred,target)
    losses=(*core,snapshot,capability,physical)
    loss=sum(losses)/7
    metrics={**details,"snapshot":snapshot.detach(),"self":capability.detach(),"body":physical.detach(),"brier":(p[v].sigmoid()-y[v]).square().mean().detach(),"joint":loss.detach()}
    return losses,metrics

def objectives(m,sets,ids,device):
    losses,metrics=task_objectives(m,sets,ids,device)
    return sum(losses)/7,metrics

def run(out,steps=20,width=64,depth=2,shared_depth=2,seed=0,checkpoint=None,device="cpu",batch_size=4):
    if steps<1 or not 1<=batch_size<=32: raise ValueError("invalid training configuration")
    out=Path(out)
    if (out/"micro.pt").exists(): raise FileExistsError("fresh output required")
    torch.set_num_threads(1);torch.manual_seed(seed)
    m=MicroNexus(width,depth,shared_depth).to(device)
    migration=inherit(m,checkpoint,("nano.shared.","nano.shared_gate")) if checkpoint else None
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0003)
    train=batches(seed,64);test=batches(seed+100,16)
    @torch.no_grad()
    def evaluate():
        m.eval()
        metrics=[]
        for ids in torch.arange(16).split(batch_size):
            _,r=objectives(m,test,ids,device)
            metrics.append((len(ids),r))
        m.train()
        return {k:sum(n*float(r[k]) for n,r in metrics)/16 for k in metrics[0][1]}
    before=evaluate()
    for i in range(steps):
        ids=torch.randint(64,(batch_size,))
        loss,_=objectives(m,train,ids,device)
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.nano.update_teacher()
    result={"synthetic":True,"steps":steps,"device":device,"inventory":inventory(width,depth,shared_depth),
            "migration":migration,"before":before,"after":evaluate(),"gate":float(m.nano.shared_gate.detach().cpu())}
    out.mkdir(parents=True,exist_ok=True)
    torch.save({"model":m.state_dict(),"width":width,"depth":depth,"shared_depth":shared_depth,"steps":steps},out/"micro.tmp")
    (out/"micro.tmp").replace(out/"micro.pt")
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=20)
    p.add_argument("--width",type=int,default=64);p.add_argument("--depth",type=int,default=2)
    p.add_argument("--shared-depth",type=int,default=2);p.add_argument("--target",type=int)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--checkpoint")
    p.add_argument("--device",default="cpu");p.add_argument("--batch-size",type=int,default=4)
    a=p.parse_args()
    if a.target: a.shared_depth=budget(a.target,a.width,a.depth)["shared_depth"]
    print(json.dumps(run(a.out,a.steps,a.width,a.depth,a.shared_depth,a.seed,a.checkpoint,a.device,a.batch_size),indent=2))
