import copy

import pytest
import torch

from nexus.proof_trace import digest, verify_trace
from nexus.v08 import MemoryWorld, fixture, run


def test_memory_world_rollout_and_gradients():
    torch.set_num_threads(1)
    obs,a,y=fixture(6,7,13)
    models=[MemoryWorld(m,o,isolate=i) for m,o,i in [(False,False,False),(False,True,False),(True,False,False),(True,True,False),(True,True,True)]]
    assert len({sum(p.numel() for p in m.parameters()) for m in models})==1
    for m in models:
        z=m.rollout(obs[:,:4],a[:,:3],a[:,3:]);assert z.shape==(6,4,1)
        (z-y[:,4:]).square().mean().backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in models[-1].context.parameters())


def test_action_isolation_exact_skip():
    obs,a,_=fixture(5,7,9);m=MemoryWorld(True,True,isolate=True).eval()
    p=m.rollout(obs[:,:4],a[:,:3],a[:,3:4]);q=m.rollout(obs[:,:4],a[:,:3],a[:,3:4]+1)
    assert torch.allclose(q-p,torch.full_like(p,.4),atol=1e-6)


def test_reset_no_history():
    obs,a,_=fixture(3,7,1);m=MemoryWorld(False,False).eval()
    x=obs[:,:4].clone();z=m.rollout(x,a[:,:3],a[:,3:]);x[:,:3]+=10
    assert torch.allclose(z,m.rollout(x,a[:,:3],a[:,3:]),atol=1e-6)


def test_replay_boundary():
    trace=dict(schema_version=1,source_commit='a'*40,environment_sha256='b'*64,theorem_sha256='c'*64,family_id='synthetic',initial_state=2,steps=[dict(before_sha256=digest(2),action='inc',after_sha256=digest(3),remaining_goals=1),dict(before_sha256=digest(3),action='double',after_sha256=digest(6),remaining_goals=0)])
    def replay(s,a):
        q={'inc':s+1,'double':s*2}[a];return q,int(q!=6)
    result=verify_trace(trace,replay);assert result['terminal'] and not result['training_allowed']
    bad=copy.deepcopy(trace);bad['steps'][0]['after_sha256']=digest(4)
    with pytest.raises(ValueError):verify_trace(bad,replay)
    bad=copy.deepcopy(trace);bad['steps'][0]['remaining_goals']=0
    with pytest.raises(ValueError):verify_trace(bad,replay)
    bad=copy.deepcopy(trace);bad['steps'][1]['before_sha256']=digest(9)
    with pytest.raises(ValueError):verify_trace(bad,replay)


def test_tiny_run():
    rows=run(0,steps=2);assert len(rows)==5 and all(len(r['id']['mse_by_step'])==12 for r in rows)
