import torch

from nexus.body_train import run
from nexus.body_world import BodyNexus, fixture


def test_isolation():
    m=BodyNexus(32)
    o,a,b,c,y=fixture(0,4)
    p,s=m.body_forecast(o,a,b,c)
    oo=o.clone();oo[b==0]+=10
    q,r=m.body_forecast(oo,a,b,c)
    torch.testing.assert_close(p[b!=0],q[b!=0])
    torch.testing.assert_close(s[:,1:],r[:,1:])

def test_permutation():
    m=BodyNexus(32)
    o,a,b,c,y=fixture(1,4)
    p,s=m.body_forecast(o,a,b,c)
    perm=torch.tensor([2,0,3,1])
    q,r=m.body_forecast(o,a,perm[b],c[:,perm.argsort()])
    torch.testing.assert_close(p,q)
    torch.testing.assert_close(s,r[:,perm])

def test_train(tmp_path):
    r=run(tmp_path,steps=2,width=32)
    assert r["synthetic"] and (tmp_path/"body.pt").exists()
