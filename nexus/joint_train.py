"""Joint synthetic replay trainer. Accelerate backend supports single device/DDP, not FSDP."""
import argparse,json,os
from pathlib import Path
import torch
from torch.utils.data import TensorDataset,DataLoader
from .neural_bus import CognitiveJoint
from .unified_train import fixture as media_fixture
from .desktop_world import fixture as desktop_fixture
from .math_train import dataset as math_fixture
from .lctf import fixture as cognitive_fixture

def data(seed,n,ood=False):
    return TensorDataset(*media_fixture(seed,n),*desktop_fixture(seed+1,n),
                         *math_fixture(seed+2,n,6 if ood else -5,10 if ood else 6),
                         *cognitive_fixture(seed+3,n))

def unpack(batch):
    return batch[:6],batch[6:12],batch[12:14],batch[14:]

def run(out,steps=100,width=64,seed=0,backend="native",device="cpu",batch_size=8):
    if steps<1 or width<4 or width%4 or batch_size<1 or batch_size>128:
        raise ValueError("invalid configuration")
    torch.set_num_threads(1);torch.manual_seed(seed)
    acc=None
    if backend=="accelerate":
        from accelerate import Accelerator,DistributedDataParallelKwargs
        from accelerate.utils import DistributedType
        acc=Accelerator(cpu=device=="cpu",mixed_precision="no",kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
        if acc.distributed_type not in (DistributedType.NO,DistributedType.MULTI_CPU,DistributedType.MULTI_GPU):
            raise ValueError("V0.19 supports single device or DDP only")
        device=acc.device
    elif backend!="native":
        raise ValueError("unknown backend")
    m=CognitiveJoint(width).to(device)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001)
    g=torch.Generator().manual_seed(seed+9)
    train=DataLoader(data(seed+10,128),batch_size=batch_size,shuffle=True,generator=g,drop_last=True)
    if acc:
        m,opt,train=acc.prepare(m,opt,train)
    if len(train)==0: raise ValueError("no training batches per rank; reduce world size or batch size")
    raw=acc.unwrap_model(m) if acc else m
    main=not acc or acc.is_main_process
    out=Path(out)
    if out.joinpath("joint.pt").exists(): raise FileExistsError("choose a fresh output directory")
    def evaluate():
        raw.eval()
        with torch.no_grad():
            batch=next(iter(DataLoader(data(seed+20,32,True),batch_size=32)))
            loss,metrics=raw(*unpack(tuple(v.to(device) for v in batch)))
        raw.train()
        return {"joint":float(loss),**{k:float(v) for k,v in metrics.items()}}
    before=evaluate()
    iterator=iter(train)
    for _ in range(steps):
        try: batch=next(iterator)
        except StopIteration:
            iterator=iter(train);batch=next(iterator)
        batch=tuple(v.to(device) for v in batch)
        loss,_=m(*unpack(batch))
        # Synchronize nonfinite decision across DDP ranks.
        bad=(~torch.isfinite(loss)).to(torch.int32)
        if acc: bad=acc.reduce(bad,reduction="sum")
        if bad.item(): raise FloatingPointError("nonfinite loss")
        opt.zero_grad()
        if acc:
            acc.backward(loss)
            norm=acc.clip_grad_norm_(m.parameters(),5)
            if acc.reduce((~torch.isfinite(norm)).to(torch.int32),reduction="sum").item():
                raise FloatingPointError("nonfinite gradient norm")
        else:
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step()
        raw.nano.update_teacher()
    if acc: acc.wait_for_everyone()
    after=evaluate()
    result={"synthetic":True,"backend":backend,"device":str(device),"steps":steps,"seed":seed,
            "width":width,"world_size":acc.num_processes if acc else 1,
            "trainable_parameters":sum(p.numel() for p in raw.parameters() if p.requires_grad),
            "before":before,"after":after}
    if main:
        out.mkdir(parents=True,exist_ok=True)
        tmp=out/"joint.tmp"
        torch.save({"model":raw.state_dict(),"width":width,"seed":seed,"steps":steps},tmp)
        os.replace(tmp,out/"joint.pt")
        (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    if acc: acc.wait_for_everyone()
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=100)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--width",type=int,default=64)
    p.add_argument("--backend",choices=("native","accelerate"),default="native")
    p.add_argument("--device",choices=("cpu","cuda"),default="cpu");p.add_argument("--batch-size",type=int,default=8)
    a=p.parse_args();print(json.dumps(run(a.out,a.steps,a.width,a.seed,a.backend,a.device,a.batch_size),indent=2))
