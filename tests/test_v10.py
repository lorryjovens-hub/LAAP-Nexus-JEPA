import pytest
import torch
from nexus.continuous import ContinuousCore,StreamState,EventGate
from nexus.v10 import fixture,control,run,restore_checkpoint

def test_counterfactual_zero_and_gradients():
    torch.set_num_threads(1);m=ContinuousCore();data=fixture(16,7);h=m.context(*data[:3]);z,_=m.predict(h,torch.zeros(16,3,1));assert torch.allclose(z,m.natural(h)[:,None,:].expand_as(z),atol=1e-6)
    m.losses(*data[:6],paired=True).backward();assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

def test_stream_resume_and_replay():
    m=ContinuousCore();obs,mask,past,*_=fixture(1,4);s=StreamState(m,'a');s.ingest(0,obs[:,0],mask[:,0],torch.zeros(1,1));r=StreamState(m,'a');r.restore(s.snapshot())
    with pytest.raises(ValueError):r.ingest(0,obs[:,0],mask[:,0],torch.zeros(1,1))
    with pytest.raises(ValueError):StreamState(m,'b').restore(s.snapshot())
    for t in range(1,4):r.ingest(t,obs[:,t],mask[:,t],past[:,t-1])
    assert torch.allclose(r.memory,m.context(obs,mask,past))

def test_gate_and_missing_views():
    gate=EventGate();assert not gate.trigger(.01,1);assert gate.trigger(.04,1) and gate.trigger(0,4) and gate.trigger(0,0,True)
    with pytest.raises(ValueError):gate.trigger(float('nan'),1)
    with pytest.raises(ValueError):ContinuousCore().encode(torch.zeros(1,2,2),torch.zeros(1,2,dtype=torch.bool))

def test_training_restore_and_control(tmp_path):
    rows=run(0,2,tmp_path);assert len(rows)==3
    m,identity=restore_checkpoint(tmp_path/'0-paired.pt');assert identity.endswith('paired');assert control(m,77,horizon=2)['model']['mean_abs_state']>=0
