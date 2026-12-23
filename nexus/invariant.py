"""Known signed-permutation sensor calibration, evaluated on unseen body frames."""
import itertools

import torch
from torch import nn
from torch.nn import functional as F

from .eval import fit_probe, r2, readout
from .objectives import var_cov


def frames():
    return torch.stack([torch.eye(2)[list(p)]*torch.tensor(s)[:,None] for p in itertools.permutations(range(2)) for s in itertools.product((-1.,1.),repeat=2)])


def fixture(n,seed):
    gen=torch.Generator().manual_seed(seed);s=torch.randn(n,2,generator=gen);a=torch.randn(n,2,generator=gen)*.4
    t=.75*s+a+.1*torch.sin(s.flip(-1));return s,a,t


class InvariantJEPA(nn.Module):
    def __init__(self,canonical):
        super().__init__();self.canonical=canonical;self.encoder=nn.Sequential(nn.Linear(2,32),nn.GELU(),nn.Linear(32,8));self.predictor=nn.Sequential(nn.Linear(10,32),nn.GELU(),nn.Linear(32,8))
    def encode(self,x,frame):
        if self.canonical:x=(frame.transpose(-1,-2)@x.unsqueeze(-1)).squeeze(-1)
        return self.encoder(x)
    def predict(self,z,a):return self.predictor(torch.cat([z,a],-1))


def observe(x,f):return (f@x.unsqueeze(-1)).squeeze(-1)


def experiment(seed,steps=240):
    fs=frames();gen=torch.Generator().manual_seed(seed+100);order=torch.randperm(len(fs),generator=gen);trf,tef=fs[order[:4]],fs[order[4:]]
    tr=fixture(1024,seed+200);te=fixture(512,seed+300);rows=[]
    for canonical in (False,True):
        torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed+400);m=InvariantJEPA(canonical);opt=torch.optim.AdamW(m.parameters(),lr=.003)
        for _ in range(steps):
            ids=torch.randint(len(tr[0]),(64,),generator=rng);s,a,t=[q[ids] for q in tr];f=trf[torch.randint(4,(64,),generator=rng)];g=trf[torch.randint(4,(64,),generator=rng)]
            z=m.encode(observe(s,f),f);z2=m.encode(observe(s,g),g);target=m.encode(observe(t,g),g)
            loss=F.mse_loss(m.predict(z,a),target.detach())+.5*F.mse_loss(z,z2)+var_cov(z)+var_cov(target)
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        with torch.no_grad():
            f=trf[0].expand(len(tr[0]),-1,-1);probe=fit_probe(m.encode(observe(tr[0],f),f),tr[0]);s,a,t=te;result={}
            for name,group in [('id',trf),('unseen_frame',tef)]:
                zz=[];pp=[]
                for frame in group:
                    f=frame.expand(len(s),-1,-1);z=m.encode(observe(s,f),f);zz.append(z);pp.append(m.predict(z,a))
                result[name]={'state_r2':sum(r2(readout(z,probe),s) for z in zz)/len(zz),'next_state_r2':sum(r2(readout(p,probe),t) for p in pp)/len(pp),'paired_latent_mse':float(torch.stack(zz).var(0,unbiased=False).mean())}
        rows.append({'canonical':canonical,'parameters':sum(p.numel() for p in m.parameters()),**result})
    return {'seed':seed,'steps':steps,'train_frames':order[:4].tolist(),'test_frames':order[4:].tolist(),'results':rows}
