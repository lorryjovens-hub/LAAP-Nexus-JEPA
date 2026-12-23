import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from .config import Config
from .data import SyntheticWorld
from .train import run


def main():
    p=argparse.ArgumentParser(prog='nexus-jepa');s=p.add_subparsers(dest='command',required=True)
    for cmd in ('train','ablate'):
        t=s.add_parser(cmd); t.add_argument('--config',default=None);t.add_argument('--out',required=True);t.add_argument('--steps',type=int);t.add_argument('--device');t.add_argument('--threads',type=int,default=1)
        if cmd=='train': t.add_argument('--resume');t.add_argument('--train-npz');t.add_argument('--test-npz')
        else: t.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);t.add_argument('--data-seeds',nargs='+',type=int,default=[2026,2027])
    g=s.add_parser('generate');g.add_argument('--config');g.add_argument('--out',required=True)
    a=p.parse_args();c=Config.load(a.config) if a.config else Config()
    if a.command=='generate':
        out=Path(a.out);out.mkdir(parents=True,exist_ok=True);w=SyntheticWorld(c.obs_dims,c.data_seed,c.action_dim)
        for name,n,offset,ood in [('train',c.train_size,1,False),('test',c.eval_size,2,False),('ood',c.eval_size,3,True)]:w.sample(n,c.horizon,c.data_seed+offset,ood).save(out/f'{name}.npz')
        return
    torch.set_num_threads(a.threads);c=replace(c,**{k:getattr(a,k) for k in ('steps','device') if getattr(a,k) is not None})
    if a.command=='train':
        r=run(c,a.out,a.resume,a.train_npz,a.test_npz);print(json.dumps({'parameters':r['parameters'],'id':r['id'],'ood':r['ood']},indent=2));return
    variants={'prediction_only':dict(regularizer='none',rollout_weight=0,inverse_weight=0,reconstruction_weight=0,decorrelation_weight=0),
              'projector':dict(regularizer='projector',rollout_weight=0,inverse_weight=0,reconstruction_weight=0,decorrelation_weight=0),
              'both':dict(regularizer='both',rollout_weight=0,inverse_weight=0,reconstruction_weight=0,decorrelation_weight=0),
              'rollout':dict(regularizer='both',inverse_weight=0,reconstruction_weight=0,decorrelation_weight=0),
              'inverse':dict(regularizer='both',rollout_weight=0,reconstruction_weight=0,decorrelation_weight=0),
              'both_aux':dict(regularizer='both',reconstruction_weight=0,decorrelation_weight=0),
              'factorized':dict(regularizer='both'),
              'ema':dict(target='ema',regularizer='both'),
              'sliced':dict(regularizer='sliced')}
    summary=[]
    for variant,kw in variants.items():
        for ds in a.data_seeds:
            for seed in a.seeds:
                cfg=replace(c,seed=seed,data_seed=ds,**kw);folder=Path(a.out)/variant/f'd{ds}-s{seed}'; existing=folder/'metrics.json'
                if existing.exists():
                    from dataclasses import asdict
                    r=json.loads(existing.read_text()); expected=json.loads(json.dumps(asdict(cfg)))
                    if r['config']!=expected: raise ValueError(f'existing experiment differs: {folder}')
                else: r=run(cfg,folder,folder/'checkpoint.pt' if (folder/'checkpoint.pt').exists() else None)
                row={'variant':variant,'seed':seed,'data_seed':ds,'id':r['id'],'ood':r['ood']};summary.append(row);print(variant,ds,seed,round(r['id']['state_r2'],4),flush=True)
                (Path(a.out)/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
if __name__=='__main__':main()
