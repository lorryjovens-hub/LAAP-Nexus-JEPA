import torch

from nexus.cognitive_bench import run
from nexus.cognitive_moe import CognitiveMoE, prediction_surprise


def test_sparse_budget():
    m=CognitiveMoE(16)
    calls=[]
    hooks=[e.register_forward_hook(lambda mod,args,out:calls.append(len(args[0]))) for e in m.experts]
    h=torch.randn(4,16);s=torch.tensor([[0.],[.9],[.1],[.8]])
    y,info=m(h,s,torch.zeros_like(s))
    assert info["active"].tolist()==[1,2,1,2]
    assert sum(calls)==6==sum(info["counts"])
    (y.square().mean()+info["balance"]).backward()
    assert m.router.weight.grad.abs().sum()>0
    for hook in hooks: hook.remove()

def test_surprise():
    x=torch.zeros(2,4,requires_grad=True)
    s=prediction_surprise(x,torch.ones_like(x))
    torch.testing.assert_close(s,torch.full((2,1),.5))
    assert not s.requires_grad

def test_benchmark():
    r=run(2)
    assert r["top1"]["experts_per_sample"]==1
    assert r["top2"]["experts_per_sample"]==2
    assert 1<r["adaptive"]["experts_per_sample"]<2
