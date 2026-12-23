import torch
from torch.nn import functional as F

from .cognitive_moe import CognitiveMoE, prediction_surprise


def fixture(seed,n):
    g=torch.Generator().manual_seed(seed)
    h=torch.randn(n,16,generator=g)
    event=torch.rand(n,1,generator=g)>.75
    observed=h+event*torch.randn(n,16,generator=g)*3
    surprise=prediction_surprise(h,observed)
    demand=torch.zeros_like(surprise)
    target=observed*.5+event*torch.sin(observed)*2
    return observed,surprise,demand,target,event

def run(steps=100,seed=0):
    if steps<1: raise ValueError("positive steps required")
    train=fixture(seed+1,512);test=fixture(seed+2,256)
    results={}
    for name,threshold in (("adaptive",.5),("top1",1.),("top2",0.)):
        torch.manual_seed(seed)
        m=CognitiveMoE(16,4,threshold)
        opt=torch.optim.AdamW(m.parameters())
        g=torch.Generator().manual_seed(seed+3)
        for _ in range(steps):
            ids=torch.randint(512,(32,),generator=g)
            h,s,d,y,_=[x[ids] for x in train]
            p,info=m(h,s,d)
            loss=F.mse_loss(p,y)+.01*info["balance"]
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            h,s,d,y,event=test
            p,info=m(h,s,d)
            results[name]={"mse":float(F.mse_loss(p,y)),
                           "event_mse":float(F.mse_loss(p[event[:,0]],y[event[:,0]])),
                           "experts_per_sample":float(info["active"].float().mean()),
                           "counts":info["counts"]}
    return results

if __name__=="__main__":
    import json
    print(json.dumps(run(),indent=2))
