import pytest
import torch
import torch.distributed.checkpoint as dcp
from nexus.scale_acceptance import run
from nexus.checkpoint_compare import compare

def test_actual_update(tmp_path):
    r=run(tmp_path/"scale",width=16,depth=1,shared_depth=1,steps=2,threads=1)
    assert r["total_parameters"]>r["trainable_parameters"]>0
    assert r["history"][-1]["shared_block_gradient_norm"]>0
    assert r["history"][-1]["shared_block_update_norm"]>0
    assert r["peak_cuda_allocated_bytes"] is None

def test_compare(tmp_path):
    def save(name,value):
        state={"model":{"w":torch.tensor([value])},
               "optimizer":{"state":{"w":{"exp_avg":torch.tensor([.1]),"step":torch.tensor(1.)}},"param_groups":[{"lr":.001}]}}
        dcp.save(state,checkpoint_id=str(tmp_path/name))
    save("a",1.);save("b",1.);save("c",2.)
    assert compare(tmp_path/"a",tmp_path/"b")["exact"]
    with pytest.raises(AssertionError): compare(tmp_path/"a",tmp_path/"c")
