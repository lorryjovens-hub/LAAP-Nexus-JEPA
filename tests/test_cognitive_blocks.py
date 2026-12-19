import torch
import pytest
from nexus.body_world import BodyNexus
from nexus.cognitive_blocks import CognitiveStack,BlockNexus
from nexus.migrate import inherit

def test_stream():
    m=CognitiveStack(32,depth=2,window=4)
    x=torch.randn(2,12,32)
    y,s=m(x)
    a,c=m(x[:,:5]);b,c=m(x[:,5:],c)
    torch.testing.assert_close(y,torch.cat((a,b),1))
    assert all(cache.shape[1]==4 for _,cache in c)
    z=x.clone();z[:,7:]+=10
    torch.testing.assert_close(y[:,:7],m(z)[0][:,:7])

def test_migration(tmp_path):
    old=BodyNexus(32)
    path=tmp_path/"old.pt"
    torch.save({"model":old.state_dict()},path)
    new=BlockNexus(32,2)
    with pytest.raises(ValueError): inherit(new,path)
    r=inherit(new,path,("blocks.","block_head."))
    assert r["inherited_tensors"]==len(old.state_dict())
    for k,v in old.state_dict().items():
        torch.testing.assert_close(v,new.state_dict()[k],rtol=0,atol=0)
    with pytest.raises(ValueError): inherit(BlockNexus(64),path,("blocks.","block_head."))

def test_grad():
    m=BlockNexus(32,2)
    x=torch.rand(2,5,27);dt=torch.ones(2,5)
    m.forecast(x,dt).square().mean().backward()
    assert all(b.memory.weight_ih.grad is not None for b in m.blocks.blocks)
