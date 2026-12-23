import pytest
import torch

from nexus.joint_train import data, run, unpack
from nexus.lctf import fixture
from nexus.neural_bus import CognitiveJoint, NeuralBus, state_targets


def test_bus_chunk_and_future():
    torch.manual_seed(1)
    m=NeuralBus(16)
    x=torch.randn(2,5,16)
    full=m(x)
    first=m(x[:,:2]);second=m(x[:,2:],first[2])
    torch.testing.assert_close(full[0],torch.cat((first[0],second[0]),1))
    y=x.clone();y[:,3:]+=10
    torch.testing.assert_close(full[0][:,:3],m(y)[0][:,:3])

def test_targets():
    x,y,g=fixture(2,32)
    s=state_targets(x)
    assert s.shape==(32,4,4)
    assert (s[:,0,1:]==0).all()
    assert (s[:,:3,3]==0).all()
    torch.testing.assert_close(s[:,2,1]+s[:,2,2],torch.ones(32))

def test_joint_gradient():
    m=CognitiveJoint(32)
    batch=next(iter(torch.utils.data.DataLoader(data(0,4),batch_size=4)))
    loss,_=m(*unpack(batch));loss.backward()
    for p in (m.bus.cell.weight_ih,m.nano.memory.weight_ih,m.nano.media.vision.weight,m.nano.symbol[0].weight,m.policy.weight):
        assert p.grad is not None and p.grad.abs().sum()>0

def test_native(tmp_path):
    r=run(tmp_path,steps=2,width=32)
    assert r["synthetic"] and (tmp_path/"joint.pt").exists()

def test_accelerate(tmp_path):
    pytest.importorskip("accelerate")
    r=run(tmp_path,steps=2,width=32,backend="accelerate")
    assert r["backend"]=="accelerate" and (tmp_path/"joint.pt").exists()
