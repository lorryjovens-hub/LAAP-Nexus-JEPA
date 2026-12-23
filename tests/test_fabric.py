import pytest
import torch

from nexus.fabric import NEEDS, FabricModel, compile_episode, encode_snapshot
from nexus.fabric_train import run, synthetic


def snapshot(t):
    return dict(timestamp=t,needs={k:.5 for k in NEEDS},emotion=dict(valence="neutral",arousal=.5,dominance=.5),attention=dict(focus="task",intensity=.5),self_presence=.5,curiosity=.5,prediction_error=None)

def test_projection():
    s=snapshot(1)
    x=encode_snapshot(s)
    s["narrative"]="private";s["active_modules"]=["private"]
    s["attention"]["top_salient"]=[("private",1)]
    torch.testing.assert_close(x,encode_snapshot(s))
    assert x.shape==(27,)
    ep=dict(schema="laap-bus-v1",source="authorized_export",training_allowed=True,snapshots=[s,snapshot(2)])
    x,dt=compile_episode(ep)
    assert dt.tolist()==[0,1]
    ep["training_allowed"]=False
    with pytest.raises(ValueError): compile_episode(ep)

def test_causal():
    m=FabricModel(32)
    x,dt=synthetic(0,1)[0];x=x[None];dt=dt[None]
    p=m.forecast(x,dt)
    y=x.clone();y[:,4:]+=1
    torch.testing.assert_close(p[:,:4],m.forecast(y,dt)[:,:4])
    m.snapshot_loss(x,dt).backward()
    assert m.bus.cell.weight_ih.grad.abs().sum()>0

def test_train(tmp_path):
    r=run(tmp_path,steps=2,width=32)
    assert r["synthetic"] and (tmp_path/"fabric.pt").exists()


def test_missing_fields():
    s=snapshot(1);del s["needs"]
    with pytest.raises(ValueError):encode_snapshot(s)
    s=snapshot(1);del s["emotion"]["arousal"]
    with pytest.raises(ValueError):encode_snapshot(s)
    s=snapshot(1);s["needs"]["competence"]="0.5"
    with pytest.raises(ValueError):encode_snapshot(s)
