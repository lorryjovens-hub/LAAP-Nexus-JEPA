"""Synthetic operator discovery; held-out trajectory selection and evaluation."""
import argparse
import json
from pathlib import Path
import numpy as np
from .discovery import Operator, discover, fit, rollout, TERMS, SCALE

# Known only to the simulator. Four different structures, including a
# stable map that the conservative coefficient certificate may reject.
WORLDS={
    'linear':(55000,25000,0,0,0,0,0,0),
    'cubic':(50000,20000,-12000,0,0,0,0,0),
    'coupled':(40000,20000,0,18000,0,0,0,0),
    'cancellation':(85000,18000,-25000,0,0,0,0,0),
}


def trajectories(op,rng,n,horizon,extent):
    x=rng.uniform(-extent,extent,n);a=rng.uniform(-extent,extent,(n,horizon));y=rollout(op,x,a)
    if y is None:raise RuntimeError('invalid simulator')
    return x,a,y


def run(seed,points=96):
    if points<16:raise ValueError('at least 16 points')
    rows=[]
    for i,(name,q) in enumerate(WORLDS.items()):
        truth=Operator(tuple(range(len(TERMS))),q);rng=np.random.default_rng(seed*100+i)
        # Narrow support and noisy transition labels; independent clean
        # validation trajectories within support. Tests never select candidates.
        x=rng.uniform(-.6,.6,points);u=rng.uniform(-.6,.6,points);y=truth(x,u)+rng.normal(0,.012,points)
        train=(x,u,y);val=trajectories(truth,rng,96,8,.6)
        id_data=trajectories(truth,rng,256,20,.6);ood=trajectories(truth,rng,256,20,1.)
        choice=discover(train,val)
        models={'linear':fit(*train,(0,1)),'dense':fit(*train,tuple(range(len(TERMS)))),'selected':choice['selected'],'certified':choice['certified'],'refined':choice['refined']}
        for variant,op in models.items():
            row=dict(seed=seed,world=name,variant=variant,terms=op.terms,coefficients=op.coefficients,certificate=op.certificate(),refined_certificate=op.refined_certificate(),refined_accepted=choice['refined_accepted'],refined_fallback=choice['refined_fallback'],candidates=choice['candidates'],accepted=choice['accepted'],fallback=choice['fallback'])
            for label,data in [('id',id_data),('ood',ood)]:
                start,a,target=data;p=rollout(op,start,a)
                row[label]={'diverged':p is None,'mse':None if p is None else float(np.mean((p-target)**2)),'last_mse':None if p is None else float(np.mean((p[:,-1]-target[:,-1])**2)),'box_violations':None if p is None else int((np.abs(p)>1).sum())}
            rows.append(row)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2,3,4]);p.add_argument('--points',type=int,default=96);a=p.parse_args()
    rows=[r for seed in a.seeds for r in run(seed,a.points)];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'results.json').write_text(json.dumps(rows,indent=2,allow_nan=False));print('evaluated',len(rows),'model-world-seed instances')

if __name__=='__main__':main()
