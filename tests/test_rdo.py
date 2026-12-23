from dataclasses import replace

import pytest
import torch

from nexus.config import Config
from nexus.data import SyntheticWorld
from nexus.rdo import RDO, VARIANTS, adaptive_penalty, objective, run


@pytest.mark.parametrize('variant', VARIANTS)
def test_rdo_gradients(variant):
    torch.set_num_threads(1); c=Config(); m=RDO(c,variant); ds=SyntheticWorld(c.obs_dims,8).sample(5,c.horizon,2)
    loss,_=objective(m,ds.obs,ds.actions);loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    m.zero_grad(set_to_none=True);z=m.fuse([x[1] for x in m.encode(ds.obs)])
    m.step(m.dynamics_state(z[:,:-1]),ds.actions).square().mean().backward()
    assert (next(m.views.parameters()).grad is None)==(variant in ('detached','adaptive'))
    assert next(m.dynamics.parameters()).grad is not None

def test_matched_bridge():
    c=Config();counts=[sum(p.numel() for p in RDO(c,v).parameters()) for v in VARIANTS[1:]]
    assert len(set(counts))==1
    assert adaptive_penalty(torch.zeros(32,8))>adaptive_penalty(torch.randn(32,8))

def test_experiment_cache(tmp_path):
    c=replace(Config(),steps=2,horizon=3,hidden=16,train_size=24,eval_size=12,batch_size=8)
    a=run(c,'detached',tmp_path);assert a==run(c,'detached',tmp_path)
    with pytest.raises(ValueError):run(replace(c,seed=99),'detached',tmp_path)
