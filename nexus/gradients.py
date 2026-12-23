"""Fixed-order PCGrad-style surgery; private heads retain summed gradients."""
import torch


def pcgrad(losses,shared,private=()):
    shared=tuple(shared);private=tuple(private);losses=tuple(losses)
    if len(losses)<2 or not shared or len({id(p) for p in shared+private})!=len(shared)+len(private):raise ValueError('invalid parameter groups')
    if any(v.ndim!=0 or not torch.isfinite(v) for v in losses):raise ValueError('invalid loss')
    grads=[]
    for loss in losses:
        g=torch.autograd.grad(loss,shared,retain_graph=True,allow_unused=True)
        grads.append(torch.cat([(v if v is not None else torch.zeros_like(p)).reshape(-1) for v,p in zip(g,shared)]))
    raw=torch.stack(grads);projected=[];conflicts=0;pairs=0
    for i,g in enumerate(raw):
        q=g.clone()
        for j,h in enumerate(raw):
            if i==j:continue
            dot=q@h;norm=h@h
            if dot<0 and norm>0:q=q-dot/norm*h
            if i<j:pairs+=1;conflicts+=int(g@h<0)
        projected.append(q)
    merged=torch.stack(projected).sum(0)
    if private:
        pg=torch.autograd.grad(sum(losses),private,allow_unused=True)
        for p,g in zip(private,pg):p.grad=None if g is None else g.detach().clone()
    offset=0
    for p in shared:p.grad=merged[offset:offset+p.numel()].view_as(p).detach().clone();offset+=p.numel()
    return {'negative_pair_fraction':conflicts/max(1,pairs),'raw_norm':float(raw.sum(0).norm()),'projected_norm':float(merged.norm())}
