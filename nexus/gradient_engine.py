"""PCGrad on explicitly selected shared parameters; task heads use ordinary mean loss."""
import torch

def project(vectors,seed=0):
    if vectors.ndim!=2 or vectors.shape[0]<2 or not torch.isfinite(vectors).all():
        raise ValueError("finite task-gradient matrix required")
    original=vectors.detach()
    result=original.clone()
    n=len(original)
    gram=original@original.T
    pairs=torch.triu_indices(n,n,offset=1,device=original.device)
    dots=gram[pairs[0],pairs[1]]
    denom=(gram.diag()[pairs[0]]*gram.diag()[pairs[1]]).clamp_min(0).sqrt()
    valid=denom>0
    cosine=dots[valid]/denom[valid]
    g=torch.Generator().manual_seed(seed)
    for i in range(n):
        for j in torch.randperm(n,generator=g).tolist():
            if i==j: continue
            dot=result[i]@original[j]
            scale=dot.clamp_max(0)/gram[j,j].clamp_min(1e-30)
            result[i]=result[i]-scale*original[j]
    return result.mean(0),{"conflict_rate":float((cosine<0).float().mean()) if len(cosine) else 0.,
                           "mean_cosine":float(cosine.mean()) if len(cosine) else 0.,
                           "active_pairs":int(valid.sum())}

def shared_parameters(model):
    prefixes=("nano.attention.","nano.memory.","nano.norm.","nano.transition.","nano.readout.","nano.shared.","nano.shared_gate","bus.cell.","bus.gate.")
    params=[p for name,p in model.named_parameters() if p.requires_grad and name.startswith(prefixes)]
    if not params: raise ValueError("no shared parameters")
    return params

def backward(losses,params,mode="pcgrad",seed=0):
    if mode not in ("mean","pcgrad") or len(losses)<2:
        raise ValueError("invalid gradient mode")
    if not all(torch.isfinite(x).item() for x in losses):
        raise FloatingPointError("nonfinite task loss")
    rows=[]
    for loss in losses:
        grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
        rows.append(torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1).float() for p,g in zip(params,grads)]))
    matrix=torch.stack(rows)
    merged,stats=project(matrix,seed)
    (sum(losses)/len(losses)).backward()
    if mode=="pcgrad":
        pos=0
        for p in params:
            n=p.numel()
            if p.grad is not None:
                p.grad.copy_(merged[pos:pos+n].reshape_as(p).to(p.dtype))
            pos+=n
    stats["mean_gradient_norm"]=float(matrix.mean(0).norm())
    stats["projected_gradient_norm"]=float(merged.norm())
    return stats
