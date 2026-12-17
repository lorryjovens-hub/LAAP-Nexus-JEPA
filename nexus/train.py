import json, random, hashlib, os
from dataclasses import asdict
from pathlib import Path
import torch
from .data import SyntheticWorld, Trajectories
from .model import Nexus
from .objectives import compute
from .eval import evaluate

def data_for(c,train_path=None,test_path=None):
    if bool(train_path)!=bool(test_path): raise ValueError("supply both train and test NPZ")
    if train_path:
        if Path(train_path).resolve()==Path(test_path).resolve(): raise ValueError("train/test paths must differ")
        train,test=Trajectories.load(train_path),Trajectories.load(test_path)
        for ds in (train,test):
            if tuple(x.shape[-1] for x in ds.obs)!=c.obs_dims or ds.actions.shape[1:]!=(c.horizon,c.action_dim): raise ValueError("dataset/config mismatch")
        return train,test,None
    w=SyntheticWorld(c.obs_dims,c.data_seed,c.action_dim)
    return w.sample(c.train_size,c.horizon,c.data_seed+1),w.sample(c.eval_size,c.horizon,c.data_seed+2),w.sample(c.eval_size,c.horizon,c.data_seed+3,True)

def fingerprint(ds):
    h=hashlib.sha256()
    for x in (*ds.obs,ds.actions,*(() if ds.state is None else (ds.state,))):
        h.update(str((tuple(x.shape),str(x.dtype))).encode()); h.update(x.contiguous().cpu().numpy().tobytes())
    return h.hexdigest()
def atomic_save(data,path):
    tmp=path.with_suffix('.tmp'); torch.save(data,tmp); os.replace(tmp,path)
def run(c,out,resume=None,train_path=None,test_path=None):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(c.seed); random.seed(c.seed)
    train,test,ood=data_for(c,train_path,test_path); hashes={"train":fingerprint(train),"test":fingerprint(test),"ood":fingerprint(ood) if ood is not None else None}
    m=Nexus(c).to(c.device); opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=c.lr)
    sampler=torch.Generator().manual_seed(c.seed+100); start=0; history=[]
    if resume:
        ck=torch.load(resume,map_location='cpu',weights_only=True)
        old,new=dict(ck['config']),asdict(c); old.pop('steps');new.pop('steps'); old.pop('device');new.pop('device')
        if old!=new or hashes!=ck['data_hashes']: raise ValueError('incompatible resume config/data')
        m.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);start=ck['step'];history=ck['history'];sampler.set_state(ck['sampler']);torch.set_rng_state(ck['rng'])
        if c.device.startswith('cuda') and ck.get('cuda_rng') is not None: torch.cuda.set_rng_state_all(ck['cuda_rng'])
        if start>c.steps: raise ValueError('resume exceeds requested steps')
    m.train()
    for step in range(start,c.steps):
        obs,a=train.batch(torch.randint(len(train.actions),(c.batch_size,),generator=sampler),c.device)
        opt.zero_grad(set_to_none=True);loss,parts=compute(m,obs,a)
        if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
        loss.backward(); grad=torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True); opt.step();m.update_teacher()
        if (step+1)%25==0 or step+1==c.steps: history.append({'step':step+1,'loss':float(loss.detach()),'grad_norm':float(grad),**{k:float(v.detach()) for k,v in parts.items()}})
        if (step+1)%100==0 or step+1==c.steps:
            atomic_save(dict(config=asdict(c),model=m.state_dict(),optimizer=opt.state_dict(),step=step+1,history=history,sampler=sampler.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if c.device.startswith('cuda') else None,data_hashes=hashes),out/'checkpoint.pt')
    result={'config':asdict(c),'data_hashes':hashes,'parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'torch':str(torch.__version__),'history':history,'id':evaluate(m,train,test),'ood':evaluate(m,train,ood) if ood is not None else None}
    (out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result
