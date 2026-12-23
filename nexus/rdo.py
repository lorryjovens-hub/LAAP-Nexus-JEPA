"""RDO-JEPA: joint vs detached dynamics bridge; original research, not SADL/SIGReg."""
import argparse
import json
import os
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .config import Config
from .eval import fit_probe, health, r2, readout
from .model import Nexus
from .objectives import mask_views, sliced_normal, var_cov
from .train import atomic_save, data_for, fingerprint

VARIANTS = ('shared', 'joint', 'detached', 'adaptive')

class RDO(Nexus):
    def __init__(self, c, variant):
        if variant not in VARIANTS or c.target != 'online':
            raise ValueError('unknown variant or unsupported target')
        super().__init__(c)
        self.variant = variant
        self.bridge = (nn.Identity() if variant == 'shared' else
                       nn.Sequential(nn.Linear(c.latent_dim, c.hidden), nn.GELU(), nn.Linear(c.hidden, c.latent_dim)))

    def dynamics_state(self, z):
        return self.bridge(z.detach() if self.variant in ('detached', 'adaptive') else z)


def adaptive_penalty(z, floor=.35):
    # Detached variance-dependent gate; not an official SADL implementation.
    q = z.reshape(-1, z.shape[-1]); std = (q.var(0, unbiased=False) + 1e-4).sqrt()
    gate = 1 + 2 * (floor - std.detach()).clamp_min(0) / floor
    return (gate * (1 - std).clamp_min(0).square()).mean()


def objective(m, obs, a):
    c = m.config; hs, zs, ps = zip(*m.encode(obs))
    mask = mask_views((*zs[0].shape[:-1], len(zs)), c.dropout, a.device)
    z, target = m.fuse(zs, mask), m.fuse(zs)
    d, t = m.dynamics_state(z), m.dynamics_state(target)
    rep = sum(sliced_normal(v) + .3 * var_cov(h) for h, v in zip(hs, zs)) / len(zs)
    align = sum(F.mse_loss(v, target) for v in zs) / len(zs)
    inv = F.mse_loss(m.inverse(torch.cat([z[:, :-1], z[:, 1:]], -1)), a)
    recon = sum(F.mse_loss(e.decoder(torch.cat([v, p], -1)), x) for e,v,p,x in zip(m.views,zs,ps,obs))/len(zs)
    pred = F.mse_loss(m.step(d[:, :-1], a), t[:, 1:])
    roll = F.mse_loss(m.rollout(d[:, 0], a), t[:, 1:])
    dyn_reg = var_cov(t) if m.variant != 'shared' else t.new_zeros(())
    adaptive = (sum(adaptive_penalty(h)+adaptive_penalty(v) for h,v in zip(hs,zs))/len(zs)+adaptive_penalty(t)) if m.variant == 'adaptive' else t.new_zeros(())
    parts = dict(rep=rep, align=align, inverse=inv, reconstruct=recon, predict=pred, rollout=roll, dynamics_reg=dyn_reg, adaptive=adaptive)
    return .8*rep+.5*align+.25*inv+.1*recon+pred+.3*roll+.8*dyn_reg+.15*adaptive, parts


@torch.no_grad()
def assess(m, train, test):
    device = next(m.parameters()).device
    def encode(ds):
        z = m.fuse([x[1] for x in m.encode(tuple(x.to(device) for x in ds.obs))])
        return z, m.dynamics_state(z)
    r0,d0 = encode(train); r,d = encode(test); a = test.actions.to(device)
    s,y = train.state.to(device),test.state.to(device); wr,wd = fit_probe(r0,s),fit_probe(d0,s)
    scale = (s-s.mean((0,1))).square().mean().clamp_min(1e-12)
    def errors(x): return ((x-y[:,1:]).square().mean((0,2))/scale).tolist()
    return dict(rep_r2=r2(readout(r,wr),y), dyn_r2=r2(readout(d,wd),y), rep_health=health(r), dyn_health=health(d), rollout=errors(readout(m.rollout(d[:,0],a),wd)), shuffled=errors(readout(m.rollout(d[:,0],a.roll(1,0)),wd)))


def run(c, variant, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); train,test,ood = data_for(c)
    identity = json.loads(json.dumps(dict(config=asdict(c), variant=variant, train=fingerprint(train), test=fingerprint(test), ood=fingerprint(ood))))
    path = out/'metrics.json'
    if path.exists():
        result = json.loads(path.read_text())
        if result['identity'] != identity: raise ValueError('existing experiment differs')
        return result
    torch.manual_seed(c.seed); model = RDO(c,variant).to(c.device); opt = torch.optim.AdamW(model.parameters(),lr=c.lr)
    rng = torch.Generator().manual_seed(c.seed+100)
    for _ in range(c.steps):
        obs,a = train.batch(torch.randint(len(train.actions),(c.batch_size,),generator=rng),c.device)
        opt.zero_grad(set_to_none=True); loss,_ = objective(model,obs,a)
        if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5,error_if_nonfinite=True); opt.step()
    model.eval(); result = dict(identity=identity, parameters=sum(p.numel() for p in model.parameters() if p.requires_grad), id=assess(model,train,test), ood=assess(model,train,ood))
    atomic_save(dict(identity=identity,model=model.state_dict()),out/'model.pt')
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(result,indent=2,allow_nan=False)); os.replace(tmp,path)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=180)
    p.add_argument('--seeds',type=int,nargs='+',default=[0,1]);p.add_argument('--worlds',type=int,nargs='+',default=[2026,2027]);p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS));p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=1)
    args=p.parse_args();torch.set_num_threads(args.threads);rows=[]
    for v in args.variants:
        for w in args.worlds:
            for s in args.seeds:
                c=replace(Config(),steps=args.steps,data_seed=w,seed=s,device=args.device,regularizer='sliced')
                row=run(c,v,Path(args.out)/v/f'd{w}-s{s}');rows.append(row);print(v,w,s,round(row['id']['rollout'][-1],4),flush=True)
                path=Path(args.out)/'summary.json';tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(rows,indent=2,allow_nan=False));os.replace(tmp,path)

if __name__=='__main__': main()
