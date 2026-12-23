import numpy as np
import pytest

from nexus.discovery import Operator, discover, fit, rollout
from nexus.v09 import run


def test_exact_certificate_and_rejection():
    op=Operator((0,1),(70000,20000));assert op.certificate()['accepted']
    assert not Operator((0,1),(90000,20000)).certificate()['accepted']
    assert not Operator((2,),(40000,)).certificate()['accepted']
    with pytest.raises(ValueError):Operator((1,0),(1,2))
    with pytest.raises(ValueError):Operator((0,),(0.5,))


def test_certified_rollout_bound():
    op=Operator((0,1,3),(40000,20000,18000));assert op.certificate()['accepted']
    r=np.random.default_rng(2);p=rollout(op,r.uniform(-1,1,100),r.uniform(-1,1,(100,100)))
    assert np.abs(p).max()<=1


def test_fit_and_discovery():
    r=np.random.default_rng(1);x=r.uniform(-1,1,200);u=r.uniform(-1,1,200);op=Operator((0,1),(50000,20000));y=op(x,u)
    q=fit(x,u,y,(0,1));assert np.max(np.abs(q(x,u)-y))<1e-4
    a=r.uniform(-1,1,(20,4));start=x[:20];choice=discover((x,u,y),(start,a,rollout(op,start,a)))
    assert choice['selected'].terms==(0,1) and choice['certified'].certificate()['accepted'] and choice['candidates']==22


def test_small_study():
    rows=run(0,32);assert len(rows)==20 and all(r['certificate']['accepted'] for r in rows if r['variant']=='certified')
    assert all(r['ood']['box_violations']==0 for r in rows if r['variant']=='certified')


def test_refined_certificate():
    op=Operator((0,1,2),(85000,18000,-25000))
    assert not op.certificate()['accepted'] and op.refined_certificate()['accepted']
    assert not Operator((0,1),(99000,50000)).refined_certificate()['accepted']
    with pytest.raises(ValueError):op.refined_certificate(0)
