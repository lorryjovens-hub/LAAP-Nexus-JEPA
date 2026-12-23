"""Original research losses; sliced normal matching is NOT official SIGReg/SADL."""
import torch
from torch.nn import functional as F


def flatten(z): return z.reshape(-1,z.shape[-1])
def covariance(z):
    z=flatten(z); q=z-z.mean(0); return q.T@q/max(1,len(q)-1)
def var_cov(z):
    z=flatten(z); cov=covariance(z); std=(cov.diag()+1e-4).sqrt()
    off=cov-torch.diag(cov.diag())
    return F.relu(1-std).square().mean()+.05*off.square().sum()/z.shape[-1]+.01*z.mean(0).square().mean()
def sliced_normal(z,projections=16):
    z=flatten(z); u=F.normalize(torch.randn(z.shape[-1],projections,device=z.device),dim=0)
    values=(z@u).sort(0).values
    q=(torch.arange(len(z),device=z.device,dtype=z.dtype)+.5)/len(z)
    target=2**.5*torch.erfinv(2*q-1)
    return F.mse_loss(values,target[:,None].expand_as(values))
def cross_cov(s,p):
    s,p=flatten(s),flatten(p); s=s-s.mean(0); p=p-p.mean(0)
    return (s.T@p/max(1,len(s)-1)).square().mean()
def mask_views(shape,p,device):
    mask=torch.rand(shape,device=device)>=p
    missing=~mask.any(-1); mask[...,0] |= missing
    return mask

def nano_objective(losses):
    """Weighted objective shared by the joint Nano trainers."""
    return (losses["latent"]+losses.get("sensor",0)+losses.get("symbol",0)
            +.2*losses.get("token",0)+.1*losses["variance"]+.01*losses["balance"])

def compute(model,obs,a):
    c=model.config; encoded=model.encode(obs)
    hs,zs,ps=zip(*encoded); n=len(zs)
    mask=mask_views((*zs[0].shape[:-1],n),c.dropout,a.device)
    context=model.fuse(zs,mask)
    target=model.fuse([x[1] for x in model.encode(obs,teacher=True)]) if model.teacher is not None else model.fuse(zs)
    losses={"predict":F.mse_loss(model.step(context[:,:-1],a),target[:,1:]),
            "align":sum(F.mse_loss(z,target) for z in zs)/n}
    reg=target.new_zeros(())
    if c.regularizer in {"projector","both"}: reg=sum(var_cov(z) for z in zs)/n
    if c.regularizer=="both": reg=reg+.3*sum(var_cov(h) for h in hs)/n
    if c.regularizer=="sliced": reg=sum(sliced_normal(z)+.3*var_cov(h) for z,h in zip(zs,hs))/n
    losses["reg"]=reg
    losses["rollout"]=F.mse_loss(model.rollout(context[:,0],a),target[:,1:])
    losses["inverse"]=F.mse_loss(model.inverse(torch.cat([context[:,:-1],context[:,1:]],-1)),a)
    losses["reconstruct"]=sum(F.mse_loss(m.decoder(torch.cat([z,p],-1)),x) for m,z,p,x in zip(model.views,zs,ps,obs))/n
    losses["decorrelate"]=sum(cross_cov(z,p) for z,p in zip(zs,ps))/n
    total=losses["predict"]+c.align_weight*losses["align"]+c.reg_weight*reg+c.rollout_weight*losses["rollout"]+c.inverse_weight*losses["inverse"]+c.reconstruction_weight*losses["reconstruct"]+c.decorrelation_weight*losses["decorrelate"]
    return total,losses
