"""Counterfactual CC-JEPA: paired interventions in a partially observed simulator."""
import argparse,json
from pathlib import Path
import torch
from .continuous import ContinuousCore,EventGate,StreamState
from .train import atomic_save

def sensors(x):return torch.stack([torch.cat([x,x.tanh()],-1),torch.cat([2*x,x.square()],-1)],-2)
def advance(x,v,a):return x+.22*v+.35*a+.08*x*a,.82*v-.12*x

def fixture(n,seed,mode='paired',extent=1.):
    g=torch.Generator().manual_seed(seed);x=(torch.rand(n,1,generator=g)*2-1)*extent;v=torch.randn(n,1,generator=g)*.6
    history=[sensors(x)];past=torch.rand(n,3,1,generator=g)*2-1
    for a in past.unbind(1):x,v=advance(x,v,a);history.append(sensors(x))
    obs=torch.stack(history,1);mask=torch.rand(n,4,2,generator=g)>.15;mask[...,0]|=~mask.any(-1)
    if mode=='expert':a=(-x).clamp(-1,1)[:,None,:].expand(-1,3,-1)
    else:a=torch.rand(n,3,1,generator=g)*2-1
    y,_=advance(x[:,None,:],v[:,None,:],a)
    return obs,mask,past,a,sensors(y),y,x,v

@torch.no_grad()
def evaluate(m,data):
    obs,mask,past,a,_,y,x,v=data;h=m.context(obs,mask,past);_,p=m.predict(h,a)
    zero=torch.zeros_like(a[:,:1]);_,p0=m.predict(h,zero);y0,_=advance(x[:,None,:],v[:,None,:],zero)
    grid=torch.linspace(-1,1,9).view(1,9,1).expand(len(x),-1,-1);_,q=m.predict(h,grid);truth,_=advance(x[:,None,:],v[:,None,:],grid)
    ids=q.abs().squeeze(-1).argmin(-1);cost=truth[torch.arange(len(x)),ids,0].abs();best=truth.abs().amin(1).squeeze(-1)
    return {'state_mse':float((p-y).square().mean()),'effect_mse':float(((p-p0)-(y-y0)).square().mean()),'zero_action_mse':float((p0-y0).square().mean()),'goal_regret':float((cost-best).mean()),'goal_abs_error':float(cost.mean())}

@torch.no_grad()
def control(m,seed,extent=2.,horizon=12):
    """Same initial contexts for all controllers; real simulator feedback each step."""
    obs,mask,past,_,_,_,x0,v0=fixture(128,seed,extent=extent)
    rows={}
    for policy in ('zero','proportional','model','oracle'):
        x,v=x0.clone(),v0.clone();h=m.context(obs,mask,past);cost=[]
        grid=torch.linspace(-1,1,9).view(1,9,1).expand(len(x),-1,-1)
        for _ in range(horizon):
            if policy=='zero':a=torch.zeros_like(x)
            elif policy=='proportional':a=(-x).clamp(-1,1)
            else:
                q=m.predict(h,grid)[1] if policy=='model' else advance(x[:,None,:],v[:,None,:],grid)[0]
                a=grid[torch.arange(len(x)),q.abs().squeeze(-1).argmin(-1)]
            x,v=advance(x,v,a);cost.append(x.abs().mean().item());o=sensors(x);h=m.observe(o,torch.ones_like(o[...,0],dtype=torch.bool),a,h)
        rows[policy]={'mean_abs_state':sum(cost)/len(cost),'final_abs_state':cost[-1]}
    return rows

def restore_checkpoint(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if ck['schema']!=1:raise ValueError('unsupported checkpoint')
    m=ContinuousCore();m.load_state_dict(ck['model']);return m.eval(),ck['model_id']

@torch.no_grad()
def stream_demo(m,seed):
    obs,mask,past,*_=fixture(1,seed);s=StreamState(m,'v1-research');gate=EventGate();events=0;age=0;last=None
    for t in range(obs.shape[1]):
        a=obs.new_zeros(1,1) if t==0 else past[:,t-1];h=s.ingest(t,obs[:,t],mask[:,t],a);z,_=m.encode(obs[:,t],mask[:,t]);age+=1
        error=0. if last is None else float((last-z).square().mean());trigger=gate.trigger(error,age,t==0)
        if trigger:events+=1;age=0
        if t+1<obs.shape[1]:last=m.predict(h,past[:,t:t+1])[0][:,0]
    resumed=StreamState(m,'v1-research');resumed.restore(s.snapshot());return {'frames':4,'event_requests':events,'restored_equal':bool(torch.equal(s.memory,resumed.memory))}

def run(seed,steps,out):
    if steps<1:raise ValueError('positive steps required')
    torch.set_num_threads(1);rows=[];out=Path(out);out.mkdir(parents=True,exist_ok=True)
    test=fixture(512,seed+1001);ood=fixture(512,seed+2001,extent=2.)
    for mode,paired in [('expert',False),('diverse',False),('diverse',True)]:
        torch.manual_seed(seed);m=ContinuousCore();opt=torch.optim.AdamW(m.parameters(),lr=.003);g=torch.Generator().manual_seed(seed+301);train=fixture(768,seed+101,mode)
        for _ in range(steps):
            ids=torch.randint(768,(64,),generator=g);batch=[x[ids] for x in train[:6]];opt.zero_grad(set_to_none=True);loss=m.losses(*batch,paired=paired)
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
            loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
        m.eval();name='paired' if paired else mode
        row=dict(seed=seed,variant=name,steps=steps,parameters=sum(p.numel() for p in m.parameters()),id=evaluate(m,test),ood=evaluate(m,ood),stream=stream_demo(m,seed+3001),control=control(m,seed+4001));rows.append(row)
        atomic_save({'schema':1,'model_id':f'cc-jepa-v1-{seed}-{name}','model':m.state_dict(),'optimizer':opt.state_dict(),'steps':steps,'sampler_rng':g.get_state(),'torch_rng':torch.get_rng_state(),'seed':seed,'variant':name},out/f'{seed}-{name}.pt')
        print(row,flush=True)
    return rows

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=200);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);a=p.parse_args();out=Path(a.out)
    rows=[]
    for seed in a.seeds:rows+=run(seed,a.steps,out);(out/'results.json').write_text(json.dumps(rows,indent=2,allow_nan=False))
if __name__=='__main__':main()
