"""Joint memory/attention and known-operator residual dynamics on a POMDP fixture."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


class MemoryWorld(nn.Module):
    def __init__(self, memory=True, operator=True, width=32, isolate=False):
        super().__init__()
        self.memory, self.operator, self.isolate = memory, operator, isolate
        self.input = nn.Linear(3, width)
        self.pos = nn.Parameter(torch.zeros(32, width))
        layer = nn.TransformerEncoderLayer(width, 4, width*2, dropout=0., batch_first=True, norm_first=True)
        self.context = nn.TransformerEncoder(layer, 1, enable_nested_tensor=False)
        self.cell = nn.GRUCell(3, width)
        self.output = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))

    def encode(self, observations, past_actions):
        b, t, d = observations.shape
        if d != 2 or not 1 <= t <= 32 or past_actions.shape != (b,t-1,1):
            raise ValueError('invalid context shape')
        prev = F.pad(past_actions,(0,0,1,0))
        x = self.input(torch.cat([observations,prev],-1))+self.pos[:t]
        mask = torch.ones(t,t,dtype=torch.bool,device=x.device).triu(1) if self.memory else ~torch.eye(t,device=x.device,dtype=torch.bool)
        return self.context(x,mask=mask)[:,-1]

    def rollout(self, observations, past_actions, future_actions):
        if future_actions.ndim != 3 or future_actions.shape[0] != len(observations) or future_actions.shape[-1] != 1 or future_actions.shape[1] < 1:
            raise ValueError('invalid action plan')
        h = self.encode(observations,past_actions)
        x = observations[:,-1,:1]
        pred = []
        for i,a in enumerate(future_actions.unbind(1)):
            sensor = torch.cat([x, x.tanh(), torch.zeros_like(a) if self.isolate else a],-1)
            h = self.cell(sensor, h if self.memory or i == 0 else torch.zeros_like(h))
            delta = self.output(h)
            x = x + .4*a + delta if self.operator else delta
            pred.append(x)
        return torch.stack(pred,1)


def fixture(n,horizon,seed,ood=False):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n,1,generator=g)*.5
    v = torch.randn(n,1,generator=g)*.45
    a = torch.rand(n,horizon,1,generator=g)*2-1
    if ood: a *= 2.5
    positions=[x]
    for u in a.unbind(1):
        x=x+.4*u+v
        v=.92*v-.045*x.tanh()
        positions.append(x)
    y=torch.stack(positions,1)
    return torch.cat([y,y.tanh()],-1),a,y


def measure(m,data,warm=4):
    obs,a,y=data
    with torch.no_grad():
        p=m.rollout(obs[:,:warm],a[:,:warm-1],a[:,warm-1:])
        err=(p-y[:,warm:]).square().mean((0,2))
    return {'mse_by_step':err.tolist(),'mean_mse':float(err.mean()),'last_mse':float(err[-1])}


def run(seed,steps=160):
    if steps<1: raise ValueError('steps must be positive')
    torch.set_num_threads(1)
    train=fixture(512,7,seed+101);test=fixture(256,15,seed+201);ood=fixture(256,15,seed+301,True)
    rows=[]
    for memory,operator,isolate in [(False,False,False),(False,True,False),(True,False,False),(True,True,False),(True,True,True)]:
        torch.manual_seed(seed);m=MemoryWorld(memory,operator,isolate=isolate)
        opt=torch.optim.AdamW(m.parameters(),lr=.003)
        rng=torch.Generator().manual_seed(seed+401)
        for _ in range(steps):
            ids=torch.randint(512,(48,),generator=rng);obs,a,y=(t[ids] for t in train)
            opt.zero_grad(set_to_none=True)
            pred=m.rollout(obs[:,:4],a[:,:3],a[:,3:]);loss=F.mse_loss(pred,y[:,4:])
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
        m.eval();rows.append(dict(seed=seed,memory=memory,operator=operator,isolate=isolate,parameters=sum(p.numel() for p in m.parameters()),steps=steps,id=measure(m,test),ood=measure(m,ood)))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=160);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);a=p.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for seed in a.seeds:
        rows+=run(seed,a.steps);tmp=out/'results.tmp';tmp.write_text(json.dumps(rows,indent=2,allow_nan=False));tmp.replace(out/'results.json')
        print(seed,[(r['memory'],r['operator'],r['isolate'],round(r['id']['last_mse'],4),round(r['ood']['last_mse'],4)) for r in rows[-5:]],flush=True)

if __name__=='__main__':main()
