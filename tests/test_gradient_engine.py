import torch
from nexus.gradient_engine import project,backward
from nexus.gradient_bench import run

def test_projection():
    g=torch.tensor([[1.,0.],[-1.,1.]])
    p,s=project(g)
    torch.testing.assert_close(p,torch.tensor([.25,.75]))
    assert s["conflict_rate"]==1
    q,s=project(torch.eye(2))
    torch.testing.assert_close(q,torch.tensor([.5,.5]))
    assert s["conflict_rate"]==0
    q,s=project(torch.zeros(2,2))
    assert torch.isfinite(q).all() and s["active_pairs"]==0

def test_heads():
    p=torch.nn.Parameter(torch.tensor([1.,1.]))
    h=torch.nn.Parameter(torch.tensor(1.))
    losses=[p[0]+h,-p[0]+p[1]]
    backward(losses,[p])
    torch.testing.assert_close(p.grad,torch.tensor([.25,.75]))
    torch.testing.assert_close(h.grad,torch.tensor(.5))

def test_benchmark(tmp_path):
    r=run(tmp_path,steps=1,width=16,batch_size=2)
    assert set(r["modes"])=={"mean","pcgrad"}
    assert len(r["before"])==7
    assert (tmp_path/"pcgrad.pt").exists()
