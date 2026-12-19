"""Compare trusted local DCP checkpoints on CPU, including AdamW state."""
import argparse,json,tempfile
from pathlib import Path
import torch
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save

def compare(a,b,rtol=1e-5,atol=1e-7):
    stats={"tensor_count":0,"max_abs_difference":0.,"exact":True}
    def walk(x,y,path):
        if isinstance(x,torch.Tensor):
            if not isinstance(y,torch.Tensor): raise AssertionError(path)
            torch.testing.assert_close(x,y,rtol=rtol,atol=atol,msg=lambda m:f"{path}: {m}")
            stats["tensor_count"]+=1
            stats["exact"] &= torch.equal(x,y)
            if x.numel():
                stats["max_abs_difference"]=max(stats["max_abs_difference"],float((x.double()-y.double()).abs().max()))
        elif isinstance(x,dict):
            if not isinstance(y,dict) or x.keys()!=y.keys(): raise AssertionError(path)
            for k in x: walk(x[k],y[k],f"{path}.{k}")
        elif isinstance(x,(tuple,list)):
            if type(x)!=type(y) or len(x)!=len(y): raise AssertionError(path)
            for i,(u,v) in enumerate(zip(x,y)): walk(u,v,f"{path}.{i}")
        elif type(x)!=type(y) or x!=y: raise AssertionError(path)
    with tempfile.TemporaryDirectory() as d:
        pa,pb=Path(d)/"a.pt",Path(d)/"b.pt"
        dcp_to_torch_save(a,pa);dcp_to_torch_save(b,pb)
        x=torch.load(pa,map_location="cpu",weights_only=True)
        y=torch.load(pb,map_location="cpu",weights_only=True)
        if set(x)!={"model","optimizer"}: raise ValueError("model and optimizer required")
        walk(x,y,"checkpoint")
    return stats

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("a");p.add_argument("b");p.add_argument("--out")
    a=p.parse_args();r=compare(a.a,a.b)
    s=json.dumps(r,indent=2,allow_nan=False)
    if a.out: Path(a.out).write_text(s)
    print(s)
