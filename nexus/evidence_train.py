"""Evidence-backed math supervision; other domains retain synthetic replay."""
import argparse,json
from pathlib import Path
import torch
from torch.utils.data import TensorDataset
from .continual import VerifiedMicro
from .trajectory import fixture,validate_split
from .micro_train import batches,task_objectives
from .evidence import load_bundle,demo_bundle

def replay(seed,cog):
    r,s,e,b=batches(seed,len(cog[0]))
    return TensorDataset(*r.tensors[:14],*cog),s,e,b

@torch.no_grad()
def math_metrics(m,data,batch_size=32):
    # Compare learned transition predictions with exact replay-derived targets.
    x,y=data
    state=effect=zero=0.;count=0
    for xx,yy in zip(x.split(batch_size),y.split(batch_size)):
        z=m.nano.symbol(xx)
        h,_,_=m.nano.routed_context(z[:,None],z.new_zeros((len(z),1,8)),z.new_zeros((len(z),1)),z.new_ones((len(z),1,1)))
        a=torch.eye(8,dtype=z.dtype).expand(len(z),-1,-1)
        p=m.nano.symbol_readout(m.nano.rollout(h.expand(-1,8,-1),a[:,:,None],z.new_ones((len(z),8,1,1)))[:,:,0])
        actual=yy-yy[:,:1]
        state+=float((p-yy).abs().sum())
        effect+=float((p-p[:,:1]-actual).abs().sum())
        zero+=float(actual.abs().sum());count+=yy.numel()
    return {"state_mae":state/count,"effect_mae":effect/count,"zero_effect_mae":zero/count,"states":len(x)}

def run(bundle,out,checkpoint=None,steps=20,width=64,depth=2,shared_depth=2,seed=0,batch_size=4,allow_authorized=False):
    if steps<1 or not 1<=batch_size<=16: raise ValueError("invalid training configuration")
    out=Path(out)
    if (out/"evidence.pt").exists(): raise FileExistsError("fresh output required")
    train_math,eval_math,manifest=load_bundle(bundle,allow_authorized)
    torch.set_num_threads(1);torch.manual_seed(seed)
    m=VerifiedMicro(width,depth,shared_depth)
    if checkpoint:
        state=torch.load(checkpoint,map_location="cpu",weights_only=True)
        m.load_state_dict(state["model"],strict=True)
    a,b=validate_split(fixture(seed+70,64),fixture(seed+71,32))
    train=replay(seed+72,a);test=replay(seed+73,b)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0003)
    @torch.no_grad()
    def score():
        m.eval()
        # Independent replay measures other task retention; evidence evaluation uses
        # every unique held-out proof state rather than a random subset.
        totals=torch.zeros(7)
        for ids in torch.arange(32).split(batch_size):
            losses,_=task_objectives(m,test,ids,"cpu")
            totals+=torch.stack(losses)*len(ids)/32
        result={"evidence_math":math_metrics(m,eval_math),
            "synthetic_replay":dict(zip(("media","desktop","math","executive","snapshot","self","body"),totals.tolist()))}
        m.train()
        return result
    before=score()
    for i in range(steps):
        g=torch.Generator().manual_seed(seed+2000+i)
        ids=torch.randint(64,(batch_size,),generator=g)
        mid=torch.randint(len(train_math[0]),(batch_size,),generator=g)
        losses,_=task_objectives(m,train,ids,"cpu",tuple(x[mid] for x in train_math))
        loss=sum(losses)/len(losses)
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.nano.update_teacher()
    after=score()
    result={"manifest":manifest,"steps":steps,"seed":seed,"before":before,"after":after,
        "regressed_replay":[k for k,v in after["synthetic_replay"].items() if v>before["synthetic_replay"][k]+1e-6]}
    out.mkdir(parents=True,exist_ok=True)
    torch.save({"model":m.state_dict(),"width":width,"depth":depth,"shared_depth":shared_depth,"steps":steps,"manifest":manifest},out/"evidence.tmp")
    (out/"evidence.tmp").replace(out/"evidence.pt")
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",required=True);p.add_argument("--out",required=True)
    p.add_argument("--demo",action="store_true");p.add_argument("--allow-authorized",action="store_true")
    p.add_argument("--checkpoint");p.add_argument("--steps",type=int,default=20)
    p.add_argument("--width",type=int,default=64);p.add_argument("--depth",type=int,default=2)
    p.add_argument("--shared-depth",type=int,default=2);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--batch-size",type=int,default=4)
    a=p.parse_args()
    if a.demo: demo_bundle(a.bundle)
    kw=vars(a);kw.pop("demo")
    print(json.dumps(run(**kw),indent=2))
