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
