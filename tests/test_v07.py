from dataclasses import replace
from itertools import product

import pytest
import torch

from nexus.invariant import InvariantJEPA, frames, observe
from nexus.mechanism import Mechanism, arithmetic_ir, compile_certificate, search, verify
from nexus.v07 import planning


@pytest.mark.parametrize('coupled',[False,True])
def test_composition(coupled):
    m=arithmetic_ir(5,2,coupled);g=(2,3);c=compile_certificate(m,g);assert verify(m,c)
    for s in product(range(5),repeat=2):
        a=search(m,s,g,10000);b=search(m,s,g,10000,c)
        assert a['solved'] and b['solved'] and a['length']==b['length'] and c.lower(s)<=a['length']
        for i in range(len(m.operators)):
            t=m.step(s,i)
            if t is not None:assert c.lower(s)<=1+c.lower(t)
    assert not verify(m,replace(c,digest='0'*64))
    p=tuple(compile_certificate(m,g,order) for order in [(0,1),(1,0)])
    assert all(verify(m,x) for x in p)
    for s in product(range(5),repeat=2):
        assert search(m,s,g,10000,p)['length']==search(m,s,g,10000)['length']
    assert not verify(m,replace(c,denominator=1,charges=tuple((1,1) for _ in m.operators)))
    assert not verify(m,replace(c,tables=((100,)*5,c.tables[1])))
    with pytest.raises(ValueError):search(m,(0,0),(0,0),1,c)

def test_ir():
    m=Mechanism.parse({'schema_version':1,'sizes':[2],'operators':[{'name':'flip','tables':[[1,0]]}]});assert m.step((0,),0)==(1,)
    with pytest.raises(ValueError):Mechanism.parse({'schema_version':1,'sizes':[2],'operators':[{'name':'bad','tables':[[9,0]]}]})
    assert search(m,(0,),(1,),0)['solved'] is False

def test_known_frame():
    torch.manual_seed(1);m=InvariantJEPA(True);x=torch.randn(8,2);f=frames();z=m.encode(observe(x,f),f);assert torch.allclose(z,m.encoder(x),atol=1e-6)
    z.sum().backward();assert next(m.parameters()).grad is not None

def test_fixture():
    r=planning(0,2,20,n=5,factors=2);assert len(r['rows'])==6 and all(x['checks']<=40 for x in r['rows'])


def test_dependency_ir():
    from nexus.proof_ir import compile_dependencies
    a=dict(id='a',kind='assumption',statement_sha256='a'*64,dependencies=[])
    b=dict(id='b',kind='theorem',statement_sha256='b'*64,dependencies=['a'])
    r=dict(schema_version=1,source_repository='https://example.org/math',source_commit='c'*40,family_id='fixture',nodes=[b,a]);x=compile_dependencies(r)
    assert x['order']==['a','b'] and x['edge_count']==1 and not x['training_allowed']
    assert x['digest']==compile_dependencies({**r,'nodes':[a,b]})['digest']
    with pytest.raises(ValueError):compile_dependencies({**r,'nodes':[b]})
    with pytest.raises(ValueError):compile_dependencies({**r,'nodes':[{**a,'dependencies':['b']},b]})
