import copy
import pytest
import torch
from nexus.trajectory import fixture,compile_episode,validate_split,POLICY
from nexus.continual import run,VerifiedMicro

def test_verification():
    ep=copy.deepcopy(fixture(1,1)[0])
    for row in ep["events"][2:]: row["approval"]="granted"
    for row in ep["events"][3:]: row["receipt"]="confirmed"
    for verdict,expected in (("passed","finish"),("failed","recover"),("unknown","reconcile")):
        ep["events"][4]["verification"]=verdict
        x,y,_=compile_episode(ep)
        assert POLICY[y[3]]=="verify" and POLICY[y[4]]==expected
    ep["events"][3]["verification"]="passed"
    with pytest.raises(ValueError): compile_episode(ep)

def test_split():
    a,b=fixture(1,4),fixture(2,4)
    validate_split(a,b)
    b[0]["lineage"]=a[0]["lineage"]
    with pytest.raises(ValueError): validate_split(a,b)

def test_causal():
    x,y,g=validate_split(fixture(1,4),fixture(2,4))[0]
    m=VerifiedMicro(16,1,1)
    a=m.cognitive(x)[0]
    z=x.clone();z[:,4,16:]+=1
    torch.testing.assert_close(a[:,:4],m.cognitive(z)[0][:,:4])

def test_resume(tmp_path):
    kw=dict(width=16,depth=1,shared_depth=1,batch_size=2)
    run(tmp_path/"a",steps=2,**kw)
    run(tmp_path/"b",steps=1,**kw)
    r=run(tmp_path/"b",steps=2,resume=True,**kw)
    assert r["start"]==1
    a=torch.load(tmp_path/"a"/"continual.pt",weights_only=True)
    b=torch.load(tmp_path/"b"/"continual.pt",weights_only=True)
    for k,v in a["model"].items(): torch.testing.assert_close(v,b["model"][k],rtol=0,atol=0)
    with pytest.raises(ValueError): run(tmp_path/"b",steps=3,resume=True,**{**kw,"seed":9})
