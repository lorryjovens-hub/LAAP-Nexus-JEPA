import json
import pytest
import torch
from nexus.evidence import demo_bundle,load_bundle,verify_record,canonical,sha,parse
from nexus.evidence_train import run

def rows(root,name):
    return [json.loads(s) for s in (root/(name+".jsonl")).read_text().splitlines()]

def rewrite(root,name,records):
    raw=b"".join(canonical(r)+b"\n" for r in records)
    (root/(name+".jsonl")).write_bytes(raw)
    m=json.loads((root/"manifest.json").read_text())
    m[name]={"sha256":sha(raw),"rows":len(records)}
    (root/"manifest.json").write_bytes(canonical(m))

def test_exact_targets(tmp_path):
    root=demo_bundle(tmp_path/"data",4)
    a,b,info=load_bundle(root)
    assert a[0].shape[1:]==(4,) and a[1].shape[1:]==(8,4)
    torch.testing.assert_close(a[0],a[1][:,0])
    assert info["train_states"]==len(a[0])
    r=rows(root,"train")[0]
    r["claimed"][3]="999"
    with pytest.raises(ValueError): verify_record(r)
    r=rows(root,"train")[0];r["ops"]=[True]
    with pytest.raises(ValueError): verify_record(r)
    r=rows(root,"train")[0];r["initial"][0]="2/1"
    with pytest.raises(ValueError): verify_record(r)

def test_integrity(tmp_path):
    root=demo_bundle(tmp_path/"data",4)
    with (root/"train.jsonl").open("ab") as f: f.write(b" ")
    with pytest.raises(ValueError,match="digest"): load_bundle(root)
    with pytest.raises(ValueError,match="duplicate JSON"): parse(b'{"a":1,"a":2}')

def test_split_and_consent(tmp_path):
    root=demo_bundle(tmp_path/"data",4)
    a=rows(root,"train");b=rows(root,"eval")
    # Same solution, new lineage: semantic overlap must still fail.
    r=dict(a[0],lineage=b[0]["lineage"])
    rewrite(root,"eval",[r]+b[1:])
    with pytest.raises(ValueError,match="leakage"): load_bundle(root)
    rewrite(root,"eval",b)
    a[0]["source"]="authorized_export"
    rewrite(root,"train",a)
    with pytest.raises(ValueError,match="opt-in"): load_bundle(root)
    load_bundle(root,allow_authorized=True)
    a[0]["training_allowed"]=False
    rewrite(root,"train",a)
    with pytest.raises(ValueError,match="authorization"): load_bundle(root,allow_authorized=True)

def test_train(tmp_path):
    root=demo_bundle(tmp_path/"data",4)
    r=run(root,tmp_path/"out",steps=2,width=16,depth=1,shared_depth=1,batch_size=2)
    assert r["after"]["evidence_math"]["states"]==r["manifest"]["eval_states"]
    assert (tmp_path/"out"/"evidence.pt").exists()
