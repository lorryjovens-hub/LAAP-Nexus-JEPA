"""Compile finite mathematical mechanisms and reproduce paired invariance tests."""
import argparse
import json
import random
import time
from pathlib import Path

import torch

from .invariant import experiment
from .mechanism import VerifiedPlanner, arithmetic_ir, compile_certificate


def planning(seed,tasks=20,budget=3000,n=24,factors=3):
    rng=random.Random(seed);rows=[]
    for coupled in (False,True):
        m=arithmetic_ir(n,factors,coupled);goal=tuple(rng.randrange(n) for _ in range(factors));c=compile_certificate(m,goal)
        starts=[tuple(rng.randrange(n) for _ in range(factors)) for _ in range(tasks)]
        portfolio=tuple(compile_certificate(m,goal,tuple((i+j)%factors for j in range(factors))) for i in range(factors))
        for method,certs in (('zero',()),('uniform',(c,)),('portfolio',portfolio)):
            begin=time.perf_counter();planner=VerifiedPlanner(m,goal,certs);out=[planner.search(s,budget) for s in starts];elapsed=time.perf_counter()-begin
            rows.append(dict(coupled=coupled,method=method,certified=bool(certs),solved=sum(r['solved'] for r in out),tasks=tasks,checks=sum(r['checks'] for r in out),expanded=sum(r['expanded'] for r in out),precompute_checks=sum(x.local_edge_checks for x in certs),audit_table_entries=len(certs)*len(m.operators)*sum(m.sizes)*2,product_states=n**factors,local_states=n*factors,denominator=c.denominator,search_seconds=elapsed,goal=goal,starts=starts,individual=out))
    return {'seed':seed,'budget':budget,'rows':rows}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--seeds',type=int,nargs='+',default=[0,1,2]);p.add_argument('--steps',type=int,default=240);p.add_argument('--tasks',type=int,default=20);p.add_argument('--budget',type=int,default=3000);a=p.parse_args()
    if min(a.steps,a.tasks,a.budget)<1:raise ValueError('positive experiment settings required')
    torch.set_num_threads(1);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);results=[]
    for s in a.seeds:
        row={'planning':planning(s,a.tasks,a.budget),'invariance':experiment(s,a.steps)};results.append(row);tmp=out/'results.tmp';tmp.write_text(json.dumps(results,indent=2,allow_nan=False));tmp.replace(out/'results.json');print(s,[(r['coupled'],r['certified'],r['solved'],r['checks']) for r in row['planning']['rows']],row['invariance']['results'],flush=True)
if __name__=='__main__':main()
