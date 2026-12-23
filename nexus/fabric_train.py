import argparse
import json
import random
from pathlib import Path

import torch

from .artifacts import atomic_save, ensure_fresh, write_json_atomic
from .fabric import FOCUS, NEEDS, VALENCE, FabricModel, compile_episode
from .joint_train import data, unpack


def synthetic(seed,n,length=8):
    rng=random.Random(seed)
    episodes=[]
    for _ in range(n):
        v=rng.random()
        rows=[]
        for i in range(length):
            v=.8*v+.2*rng.random()
            rows.append(dict(timestamp=i,needs={k:v for k in NEEDS},
                emotion=dict(valence=VALENCE[int(v*len(VALENCE))],arousal=v,dominance=1-v),
                attention=dict(focus=FOCUS[int(v*len(FOCUS))],intensity=v),
                self_presence=v,curiosity=1-v,prediction_error=None if i==0 else abs(v-.5)))
        episodes.append(compile_episode(dict(schema="laap-bus-v1",source="synthetic",training_allowed=True,snapshots=rows)))
    return episodes

def load_export(path):
    # Caller must independently verify authorization; flag alone is not proof.
    with open(path,encoding="utf8") as f:
        return [compile_episode(json.loads(line)) for line in f if line.strip()]

def run(out,steps=100,width=64,seed=0,export=None,eval_export=None):
    if steps<1 or width<4 or width%4: raise ValueError("invalid configuration")
    if bool(export)!=bool(eval_export): raise ValueError("separate training and evaluation exports required")
    if export and Path(export).resolve()==Path(eval_export).resolve(): raise ValueError("separate files required")
    out=Path(out)
    ensure_fresh(out,"fabric.pt")
    ensure_fresh(out,"metrics.json")
    torch.set_num_threads(1);torch.manual_seed(seed)
    train=load_export(export) if export else synthetic(seed,64)
    test=load_export(eval_export) if export else synthetic(seed+1,32)
    if not train or not test: raise ValueError("empty data")
    m=FabricModel(width)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001)
    replay=data(seed+10,128)
    def loss(ep):
        x,dt=ep
        return m.snapshot_loss(x[None],dt[None])
    @torch.no_grad()
    def evaluate():
        m.eval()
        value=float(torch.stack([loss(ep) for ep in test]).mean())
        m.train()
        return value
    before=evaluate()
    for i in range(steps):
        ids=torch.randint(len(replay),(4,))
        joint,_=m(*unpack(tuple(v[ids] for v in replay.tensors)))
        snapshot=loss(train[i%len(train)])
        total=joint+snapshot
        if not torch.isfinite(total): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();total.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.nano.update_teacher()
    after=evaluate()
    atomic_save({"model":m.state_dict(),"width":width,"steps":steps},out/"fabric.pt")
    result=dict(synthetic=not bool(export),steps=steps,before=before,after=after,
                train_episodes=len(train),eval_episodes=len(test))
    write_json_atomic(result,out/"metrics.json")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=100)
    p.add_argument("--width",type=int,default=64);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--export");p.add_argument("--eval-export")
    a=p.parse_args();print(json.dumps(run(a.out,a.steps,a.width,a.seed,a.export,a.eval_export),indent=2))
