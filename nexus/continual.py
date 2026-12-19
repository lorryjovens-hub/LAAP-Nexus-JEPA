"""Offline joint training with independently labeled verification phase."""
import argparse,hashlib,json
from pathlib import Path
import torch
from torch import nn
from torch.utils.data import TensorDataset
from .micro import MicroNexus
from .micro_train import batches,objectives
from .migrate import inherit
from .trajectory import fixture,load_jsonl,validate_split,POLICY

class VerifiedMicro(MicroNexus):
    def __init__(self,width=64,depth=2,shared_depth=2):
        super().__init__(width,depth,shared_depth)
        self.verification_input=nn.Linear(5,width,bias=False)
        self.verify_head=nn.Linear(width,1)
    def cognitive(self,x):
        b,t,_=x.shape
        if x.shape[-1]!=21: raise ValueError("LCTF v2 required")
        z=self.events(x[...,:16])+self.verification_input(x[...,16:])
        a=z.new_zeros(b,t,8)
        times=torch.arange(t,device=z.device,dtype=z.dtype).expand(b,-1)
        h,balance,budget=self.nano.routed_context(z,a,times,z.new_zeros(b,t,1))
        s,readout,_=self.bus(h)
        p=torch.cat((self.policy(h+s),self.verify_head(h+s)),-1)
        return p,self.recall(s),readout,balance,budget

def run(out,steps=20,width=64,depth=2,shared_depth=2,seed=0,device="cpu",batch_size=4,
        checkpoint=None,resume=False,export=None,eval_export=None,save_every=10):
    if steps<1 or save_every<1 or not 1<=batch_size<=16: raise ValueError("invalid configuration")
    if bool(export)!=bool(eval_export) or (resume and checkpoint): raise ValueError("invalid input combination")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    path=out/"continual.pt"
    if path.exists()!=resume: raise ValueError("checkpoint existence must match resume")
    train_rows=load_jsonl(export) if export else fixture(seed+40,64)
    eval_rows=load_jsonl(eval_export) if export else fixture(seed+41,16)
    if len(train_rows)<batch_size or not eval_rows: raise ValueError("insufficient episodes")
    train_cog,eval_cog=validate_split(train_rows,eval_rows)
    fingerprint=hashlib.sha256(json.dumps([train_rows,eval_rows],sort_keys=True,separators=(",",":")).encode()).hexdigest()
    config=dict(width=width,depth=depth,shared_depth=shared_depth,seed=seed,device=str(device),batch_size=batch_size,fingerprint=fingerprint)
    torch.set_num_threads(1);torch.manual_seed(seed)
    m=VerifiedMicro(width,depth,shared_depth).to(device)
    def dataset(seed,cog):
        n=len(cog[0]);r,s,e,b=batches(seed,n)
        return TensorDataset(*r.tensors[:14],*cog),s,e,b
    train=dataset(seed,train_cog);test=dataset(seed+100,eval_cog)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0003)
    start=0
    if resume:
        state=torch.load(path,map_location="cpu",weights_only=True)
        if state["config"]!=config: raise ValueError("resume configuration mismatch")
        m.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
        start=state["step"];torch.set_rng_state(state["rng"])
        if str(device).startswith("cuda"): torch.cuda.set_rng_state_all(state["cuda_rng"])
    elif checkpoint:
        inherit(m,checkpoint,("verification_input.","verify_head."))
    if steps<=start: raise ValueError("steps must exceed saved step")
    @torch.no_grad()
    def score():
        m.eval()
        n=len(eval_cog[0]);totals={}
        for ids in torch.arange(n).split(batch_size):
            _,r=objectives(m,test,ids,device)
            for k,v in r.items(): totals[k]=totals.get(k,0.)+len(ids)*float(v)/n
        x,y,_=(v.to(device) for v in eval_cog)
        predictions=[]
        for chunk in x.split(batch_size): predictions.append(m.cognitive(chunk)[0].argmax(-1))
        p=torch.cat(predictions)
        finish=POLICY.index("finish");verify=POLICY.index("verify")
        totals["premature_finish_rate"]=float(((p==finish)&(y!=finish)).sum()/(y!=finish).sum().clamp_min(1))
        totals["verify_recall"]=float(((p==verify)&(y==verify)).sum()/(y==verify).sum().clamp_min(1))
        m.train()
        return totals
    before=score()
    for i in range(start,steps):
        g=torch.Generator().manual_seed(seed+1000+i)
        ids=torch.randint(len(train_rows),(batch_size,),generator=g)
        loss,_=objectives(m,train,ids,device)
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.nano.update_teacher()
        if (i+1)%save_every==0 or i+1==steps:
            torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),config=config,step=i+1,rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith("cuda") else []),out/"continual.tmp")
            (out/"continual.tmp").replace(path)
    result=dict(synthetic=not bool(export),start=start,steps=steps,before=before,after=score(),config=config)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=20)
    p.add_argument("--width",type=int,default=64);p.add_argument("--depth",type=int,default=2)
    p.add_argument("--shared-depth",type=int,default=2);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="cpu");p.add_argument("--batch-size",type=int,default=4)
    p.add_argument("--checkpoint");p.add_argument("--resume",action="store_true")
    p.add_argument("--export");p.add_argument("--eval-export");p.add_argument("--save-every",type=int,default=10)
    a=p.parse_args();print(json.dumps(run(**vars(a)),indent=2))
