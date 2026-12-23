"""Train/evaluate a unified transformer on independent synthetic trajectories or feature NPZ.
External encoders/tokenizers are not bundled; NPZ stores synchronized feature embeddings.
"""
import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch

from .data import SyntheticWorld, Trajectories
from .eval import fit_probe, r2, readout
from .gradients import pcgrad
from .train import atomic_save, fingerprint
from .transformer import LossBalancer, PredictiveTransformer, TransformerConfig, conformal_radius


def load_npz(path,c):
    import numpy as np
    ds=Trajectories.load(path)
    with np.load(path,allow_pickle=False) as f:
        tok=torch.from_numpy(f['next_tokens'].copy());mask=torch.from_numpy(f['available'].copy())
    if tok.dtype!=torch.long or tok.shape!=ds.actions.shape[:2] or (tok<0).any() or (tok>=c.vocab).any(): raise ValueError('invalid next_tokens')
    if mask.dtype!=torch.bool or mask.shape!=(*ds.obs[0].shape[:2],len(c.dims)) or not mask.any(-1).all(): raise ValueError('invalid availability')
    return ds,tok,mask


def fixture(c,seed):
    w=SyntheticWorld(c.dims,seed,c.action); result=[]
    for i,n in enumerate((512,96,128)):
        ds=w.sample(n,8,seed+i+1);tok=((ds.state[:,1:,0].tanh()+1)*15).long().clamp(0,29)+1
        result.append((ds,tok,torch.ones(n,9,len(c.dims),dtype=torch.bool)))
    return result


def run(out,steps=180,seed=0,world=2026,temporal=True,adaptive=True,paths=None,surgery=False):
    if steps<1 or (surgery and adaptive): raise ValueError('positive steps; surgery requires fixed weights')
    torch.set_num_threads(1);torch.manual_seed(seed);c=TransformerConfig(temporal=temporal)
    splits=[load_npz(p,c) for p in paths] if paths else fixture(c,world)
    hashes=[fingerprint(s[0]) for s in splits]
    if len(set(hashes))!=3: raise ValueError('duplicate data split')
    train,tokens,available=splits[0];m=PredictiveTransformer(c);balance=LossBalancer();opt=torch.optim.AdamW(m.parameters(),lr=.002)
    shared=list(m.adapters.parameters())+list(m.action.parameters())+[m.position]+list(m.temporal.parameters())
    private=list(m.predict.parameters())+list(m.logscale.parameters())+list(m.token.parameters())+list(m.inverse.parameters())
    gradient_reports=[]
    for _ in range(steps):
        ids=torch.randint(len(tokens),(32,));mask=available[ids].clone();drop=mask&(torch.rand(mask.shape)>.15);mask=torch.where(drop.any(-1,keepdim=True),drop,mask)
        opt.zero_grad(set_to_none=True);parts=m.losses(tuple(x[ids] for x in train.obs),mask,train.actions[ids],tokens[ids]);loss=balance(parts,adaptive)
        if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
        if surgery:
            gradient_reports.append(pcgrad([parts['predict']+.1*parts['probability'],.2*parts['token'],.3*parts['inverse']+parts['regularize']+.5*parts['align']],shared,private))
        else: loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
    m.eval();balance.eval()
    with torch.no_grad():
        def evaluate(split):
            d,t,a=split;z,_=m.encode(d.obs,a);mu,ls,logits=m(z[:,:-1],d.actions);return z,mu,ls,logits,t,d
        z,_,_,_,_,_=evaluate(splits[0]);cz,cm,cs,_,_,_=evaluate(splits[1]);q,mu,ls,logits,t,test=evaluate(splits[2]);rad=conformal_radius(cm,cs,cz[:,1:]);cover=(((q[:,1:]-mu).abs()*(-ls).exp()).flatten(1).amax(1)<=rad).float().mean()
        result=dict(steps=steps,seed=seed,world=world,temporal=temporal,adaptive=adaptive,parameters=sum(p.numel() for p in m.parameters()),token_accuracy=float((logits.argmax(-1)==t).float().mean()),latent_mse=float((mu-q[:,1:]).square().mean()),trajectory_coverage=float(cover),radius=float(rad),data_hashes=hashes,synthetic=not bool(paths))
        if train.state is not None and test.state is not None:
            probe=fit_probe(z,train.state);result['state_r2']=r2(readout(q,probe),test.state);result['next_state_r2']=r2(readout(mu,probe),test.state[:,1:])
    result['surgery']=surgery
    if gradient_reports: result['gradient_conflict_fraction']=sum(r['negative_pair_fraction'] for r in gradient_reports)/len(gradient_reports)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);atomic_save(dict(config=asdict(c),model=m.state_dict(),balancer=balance.state_dict(),radius=rad,data_hashes=hashes),out/'unified.pt');(out/'metrics.json').write_text(json.dumps(result,indent=2,allow_nan=False));return result


def restore(path):
    ck=torch.load(path,map_location='cpu',weights_only=True);m=PredictiveTransformer(TransformerConfig(**ck['config']));m.load_state_dict(ck['model']);return m.eval(),ck['radius']

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--steps',type=int,default=180);p.add_argument('--seed',type=int,default=0);p.add_argument('--world',type=int,default=2026);p.add_argument('--no-history',action='store_true');p.add_argument('--fixed',action='store_true');p.add_argument('--surgery',action='store_true');p.add_argument('--npz',nargs=3,metavar=('TRAIN','CAL','TEST'));a=p.parse_args();print(json.dumps(run(a.out,a.steps,a.seed,a.world,not a.no_history,not a.fixed,a.npz,a.surgery),indent=2))
