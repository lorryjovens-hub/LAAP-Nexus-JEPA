"""Residual bridge ablations on the identical V0.3 data/evaluation protocol."""
import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .config import Config
from .rdo import RDO, assess, objective
from .train import atomic_save, data_for

VARIANTS = ('shared', 'plain', 'residual', 'residual_cycle')

class Bridge(RDO):
    def __init__(self, c, kind):
        if kind not in VARIANTS:
            raise ValueError('unknown bridge')
        super().__init__(c, 'shared' if kind == 'shared' else 'joint')
        self.kind = kind
        if kind.startswith('residual'):
            nn.init.zeros_(self.bridge[-1].weight)
            nn.init.zeros_(self.bridge[-1].bias)
        if kind == 'residual_cycle':
            self.reverse = nn.Linear(c.latent_dim, c.latent_dim)
            nn.init.eye_(self.reverse.weight)
            nn.init.zeros_(self.reverse.bias)

    def dynamics_state(self, z):
        h = self.bridge(z)
        return z + h if self.kind.startswith('residual') else h


def loss_for(model, obs, actions):
    total, terms = objective(model, obs, actions)
    if model.kind == 'residual_cycle':
        z = model.fuse([v[1] for v in model.encode(obs)])
        d = model.dynamics_state(z)
        cycle = F.mse_loss(model.reverse(d), z.detach())
        total = total + .3 * cycle + .05 * F.mse_loss(d, z)
        terms['cycle'] = cycle
    return total, terms


def fit(c, kind, train, out=None):
    torch.manual_seed(c.seed)
    model = Bridge(c, kind).to(c.device)
    opt = torch.optim.AdamW(model.parameters(), lr=c.lr)
    rng = torch.Generator().manual_seed(c.seed+100)
    for _ in range(c.steps):
        obs, a = train.batch(torch.randint(len(train.actions),(c.batch_size,),generator=rng), c.device)
        opt.zero_grad(set_to_none=True)
        loss, _ = loss_for(model, obs, a)
        if not torch.isfinite(loss):
            raise FloatingPointError('nonfinite objective')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
        opt.step()
    if out is not None:
        atomic_save({'kind':kind,'model':model.state_dict()}, Path(out))
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=180)
    p.add_argument('--seeds', type=int, nargs='+', default=[0,1])
    p.add_argument('--worlds', type=int, nargs='+', default=[2026,2027])
    a = p.parse_args(); torch.set_num_threads(1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); rows = []
    for w in a.worlds:
        for s in a.seeds:
            c = replace(Config(), seed=s, data_seed=w, steps=a.steps, regularizer='sliced')
            train, test, ood = data_for(c)
            for k in VARIANTS:
                m = fit(c,k,train)
                row = dict(kind=k, seed=s, world=w, steps=a.steps, parameters=sum(p.numel() for p in m.parameters()), id=assess(m,train,test), ood=assess(m,train,ood))
                rows.append(row)
                tmp=out/'bridge.tmp'; tmp.write_text(json.dumps(rows,indent=2,allow_nan=False)); tmp.replace(out/'bridge.json')
                print(k,w,s,round(row['id']['rollout'][-1],4),flush=True)

if __name__ == '__main__':
    main()
