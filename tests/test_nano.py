import torch

from nexus.math_train import dataset
from nexus.nano import NexusNano
from nexus.nano_train import objective, run
from nexus.unified_train import fixture


def test_joint_shared_gradients():
    m=NexusNano(32)
    for fn,data in ((m.media_losses,fixture(1,2,5)),(m.math_losses,dataset(2,4))):
        m.zero_grad()
        objective(fn(*data)).backward()
        assert m.memory.weight_hh.grad.abs().sum()>0 or m.memory.weight_ih.grad.abs().sum()>0
        assert m.moe.router.weight.grad.abs().sum()>0
        assert m.transition.weight_ih.grad.abs().sum()>0
    assert all(p.grad is None for p in m.target.parameters())
    assert all(p.grad is None for p in m.symbol_teacher.parameters())

def test_routing_causal():
    m=NexusNano(32).eval()
    z=torch.randn(2,5,32);a=torch.randn(2,5,8)
    t=torch.arange(5).float().expand(2,-1);d=torch.zeros(2,5,1)
    h=m.routed_context(z,a,t,d)[0]
    z[:,3:]+=100;a[:,3:]+=100
    torch.testing.assert_close(h[:,:3],m.routed_context(z,a,t,d)[0][:,:3])

def test_resume(tmp_path):
    a=tmp_path/"a";b=tmp_path/"b"
    run(a,1,width=32)
    r=run(a,2,width=32,resume=True)
    direct=run(b,2,width=32)
    assert r["step"]==2 and r["synthetic"]
    assert r["metrics"]==direct["metrics"]
    x=torch.load(a/"checkpoint.pt",weights_only=True)["model"]
    y=torch.load(b/"checkpoint.pt",weights_only=True)["model"]
    for k in x: torch.testing.assert_close(x[k],y[k])
