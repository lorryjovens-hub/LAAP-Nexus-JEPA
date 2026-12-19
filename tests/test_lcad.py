import copy
import torch
import pytest
from nexus.lctf import compile_episode,fixture,ACTIONS
from nexus.lcad_train import LCAD,run

def episode():
    return {"schema":"lctf-1","source":"synthetic","training_allowed":True,"events":[
        {"seq":0,"goal":"edit","approval":"none","receipt":"none"},
        {"seq":1,"goal":"none","approval":"pending","receipt":"none"},
        {"seq":2,"goal":"none","approval":"granted","receipt":"none"},
        {"seq":3,"goal":"none","approval":"granted","receipt":"unknown"}]}

def test_compile():
    e=episode()
    x,y,g=compile_episode(e)
    assert x.shape==(4,16)
    assert y.tolist()==[0,1,2,ACTIONS.index("reconcile")]
    e["training_allowed"]=False
    with pytest.raises(ValueError): compile_episode(e)

def test_reject_future_and_private_fields():
    for key,value in (("receipt","confirmed"),("private_text","secret")):
        e=episode();e["events"][1][key]=value
        with pytest.raises(ValueError): compile_episode(e)

def test_causal_and_gradients():
    m=LCAD(32)
    x,y,g=fixture(0,8)
    p=m(x)[0]
    later=x.clone();later[:,3:]+=3
    torch.testing.assert_close(p[:,:3],m(later)[0][:,:3])
    torch.nn.functional.cross_entropy(p.flatten(0,1),y.flatten()).backward()
    assert m.nano.memory.weight_ih.grad.abs().sum()>0

def test_train(tmp_path):
    r=run(tmp_path,steps=2,width=32)
    assert r["synthetic"] and (tmp_path/"lcad.pt").exists()
