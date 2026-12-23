import torch

from nexus.self_memory import SelfMemory, fixture
from nexus.self_train import SelfNexus, run


def test_causal():
    m=SelfNexus(32)
    d,y,v=fixture(1,4,8)
    p=m.self_logits(d,y,v)
    yy=y.clone();yy[:,4:]=1-yy[:,4:]
    torch.testing.assert_close(p[:,:5],m.self_logits(d,yy,v)[:,:5])

def test_unverified():
    m=SelfMemory(32)
    d,y,v=fixture(2,4,8)
    p=m(d,y,v)
    yy=y.clone();yy[~v]=float("nan")
    torch.testing.assert_close(p,m(d,yy,v))

def test_train(tmp_path):
    r=run(tmp_path,steps=2,width=32)
    assert r["synthetic"] and (tmp_path/"self.pt").exists()
