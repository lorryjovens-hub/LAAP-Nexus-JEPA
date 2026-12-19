import torch
from nexus.continual import VerifiedMicro
from nexus.distributed_train import DistributedObjective
from nexus.evidence_train import replay
from nexus.trajectory import fixture,validate_split
from nexus.micro_train import task_objectives

def test_wrapper(tmp_path):
    torch.set_num_threads(1);torch.manual_seed(9)
    old=VerifiedMicro(16,1,1)
    with torch.no_grad(): old.nano.shared_gate.fill_(.12)
    p=tmp_path/"old.pt"
    torch.save({"model":old.state_dict()},p)
    root=DistributedObjective(16,1,1,p)
    assert root.model.nano.shared_gate.shape==(1,)
    assert not any(p.ndim==0 for p in root.parameters())
    a,_=validate_split(fixture(2,4),fixture(3,4))
    sets=replay(4,a);ids=torch.arange(4)
    expected,_=task_objectives(old,sets,ids,"cpu")
    actual=root(sets,ids,"cpu")
    torch.testing.assert_close(actual,torch.stack(expected))
    actual.mean().backward()
    assert root.model.nano.shared_gate.grad is not None

def test_static_moe():
    from nexus.cognitive_moe import CognitiveMoE
    torch.manual_seed(3)
    m=CognitiveMoE(16)
    with torch.no_grad():
        m.router.weight.zero_()
        m.router.bias.copy_(torch.tensor([10.,0.,-1.,-2.]))
    h=torch.randn(4,16)
    s=torch.zeros(4,1)
    expected,info=m(h,s,s)
    assert info["counts"]==[4,0,0,0]
    m.static_gradients=True
    actual,info=m(h,s,s)
    torch.testing.assert_close(actual,expected)
    actual.sum().backward()
    for expert in m.experts[1:]:
        assert all(p.grad is not None and p.grad.count_nonzero()==0 for p in expert.parameters())
