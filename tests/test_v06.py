import pytest
import torch

from nexus.gradients import pcgrad
from nexus.memory import CognitiveMemory, fixture
from nexus.science import audit_trace, distances, replay, search


def test_exact_replay_and_budget():
    assert replay(3,6,['double']);assert not replay(3,6,['halve']);assert not replay(3,6,['inc']);assert distances(6)[3]==1
    r=search(3,6,lambda s,t:[0]*len(s),3);assert r['solved'] and r['checks']==3 and replay(3,6,r['actions'])
    r=search(3,6,lambda s,t:[0]*len(s),2);assert not r['solved'] and r['checks']==2

def test_trace_gate():
    r=dict(source_commit='a'*40,family_id='toy',statement='3 -> 6',actions=['double'],verifier_id='exact-arithmetic',verified=True)
    assert not audit_trace(r,lambda _:False)['replay_passed'];assert audit_trace(r,lambda row:replay(3,6,row['actions']))['replay_passed']
    with pytest.raises(ValueError):audit_trace({**r,'source_commit':'main'},lambda _:True)

def test_streaming_equivalence():
    x,_=fixture(4,8,3);m=CognitiveMemory();y,h=m(x);s=None;ys=[]
    for t in x.unbind(1):q,s=m.step(t,s);ys.append(q)
    assert torch.equal(y,torch.stack(ys,1)) and torch.equal(h,s)
    assert not torch.equal(m(x)[0][:,-1],m(x[:,1:])[0][:,-1])

def test_gradient_surgery():
    w=torch.nn.Parameter(torch.tensor([1.,1.]));p=torch.nn.Parameter(torch.tensor(2.));a=w[0]+p;b=-w[0]+w[1]+2*p
    report=pcgrad([a,b],[w],[p]);assert report['negative_pair_fraction']==1 and p.grad==3 and torch.isfinite(w.grad).all();assert torch.allclose(w.grad,torch.tensor([.5,1.5]))

def test_surgery_in_joint_trainer(tmp_path):
    from nexus.v05 import run
    r=run(tmp_path,steps=2,adaptive=False,surgery=True)
    assert r['surgery'] and 0<=r['gradient_conflict_fraction']<=1
    with pytest.raises(ValueError):run(tmp_path,steps=2,adaptive=True,surgery=True)

def test_catalog_manifest():
    from nexus.mug import family_split, manifest
    c=dict(source_commit='a'*40,source_repository='https://example.org/math',families=[dict(id='001',title='Tensor invariance',discipline='Algebra',lean_docs=['proof'])],manuscripts=[dict(family_id='001',title='Tensor proof',status='verified')])
    r=manifest(c);f=r['families'][0];assert set(f['tags'])=={'contraction','invariance'} and f['lean_links']==1 and not f['training_allowed'] and f['split']==family_split('001')
    with pytest.raises(ValueError):manifest({**c,'manuscripts':[dict(family_id='002',title='unknown')]})

def test_exact_potential():
    from nexus.potential import project, violations
    from nexus.science import ACTIONS, step
    edges=[[y for a in ACTIONS if (y:=step(x,a)) is not None] for x in range(64)]
    for g in [0,19,63]:
        raw=[100]*64;q,checks=project(edges,g,raw);d=distances(g)
        assert violations(edges,g,q)==0 and q==[d[x] for x in range(64)] and checks>0
    with pytest.raises(ValueError):project([[1],[]],1,[1.2,0])
