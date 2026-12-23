"""Evaluation in a fixed physical state space."""
import torch

from .objectives import covariance, flatten


def health(z):
    v=torch.linalg.eigvalsh(covariance(z)).clamp_min(0); total=v.sum()
    p=v/total.clamp_min(1e-12)
    return {"std":float(v.mean().sqrt()),"effective_rank":float((-p*p.clamp_min(1e-12).log()).sum().exp()) if total>1e-10 else 0.0,"variance":float(total)}
def fit_probe(z,s):
    z,s=flatten(z).double(),flatten(s).double(); x=torch.cat([z,torch.ones_like(z[:,:1])],-1)
    return torch.linalg.solve(x.T@x+1e-3*torch.eye(x.shape[-1],device=x.device,dtype=x.dtype),x.T@s).float()
def readout(z,w): return torch.cat([z,torch.ones_like(z[...,:1])],-1)@w
def r2(pred,target):
    p,t=flatten(pred),flatten(target); return float(1-(p-t).square().sum()/(t-t.mean(0)).square().sum().clamp_min(1e-12))
@torch.no_grad()
def evaluate(model,train,test):
    device=next(model.parameters()).device; model.eval()
    def enc(ds): return [z for _,z,_ in model.encode(tuple(x.to(device) for x in ds.obs))]
    tr,te=enc(train),enc(test); z=model.fuse(te); a=test.actions.to(device)
    pred=model.rollout(z[:,0],a); wrong=model.rollout(z[:,0],a.roll(1,0)); target=z[:,1:]
    scale=(target-target.mean((0,1))).square().mean().clamp_min(1e-12)
    def bystep(x,y):
        return ((x-y).square().mean((0,2))).tolist()
    result={"health":health(z),"view_health":[health(v) for v in te],"latent_nmse":[x/float(scale) for x in bystep(pred,target)],"shuffled_latent_nmse":[x/float(scale) for x in bystep(wrong,target)]}
    if train.state is not None and test.state is not None:
        s=train.state.to(device); y=test.state.to(device); w=fit_probe(model.fuse(tr),s); w0=fit_probe(tr[0],s)
        denom=float((s-s.mean((0,1))).square().mean().clamp_min(1e-12))
        result.update(state_r2=r2(readout(z,w),y),single_view_r2=[r2(readout(x,w),y) for x in te],cross_view_r2=[r2(readout(x,w0),y) for x in te],state_rollout_nmse=[x/denom for x in bystep(readout(pred,w),y[:,1:])],shuffled_state_nmse=[x/denom for x in bystep(readout(wrong,w),y[:,1:])])
    return result
