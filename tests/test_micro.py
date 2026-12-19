import torch
from nexus.cognitive_blocks import BlockNexus
from nexus.micro import MicroNexus,inventory,budget
from nexus.micro_train import batches,objectives,run
from nexus.migrate import inherit

def test_budget():
    m=MicroNexus(32,2,2)
    assert inventory(32,2,2)["total"]==sum(p.numel() for p in m.parameters())
    r=budget()
    print(r)
    assert r["relative_error"]<.05

def test_migrate_and_grad(tmp_path):
    torch.set_num_threads(1)
    old=BlockNexus(32,2)
    path=tmp_path/"old.pt"
    torch.save({"model":old.state_dict(),"width":32},path)
    m=MicroNexus(32,2,2)
    inherit(m,path,("nano.shared.","nano.shared_gate"))
    batch=batches(1,4);ids=torch.arange(4)
    a,x=objectives(old,batch,ids,"cpu")
    b,y=objectives(m,batch,ids,"cpu")
    torch.testing.assert_close(a,b)
    for k in x: torch.testing.assert_close(x[k],y[k])
    b.backward()
    assert m.nano.shared_gate.grad is not None
    with torch.no_grad(): m.nano.shared_gate.fill_(.1)
    m.zero_grad()
    objectives(m,batch,ids,"cpu")[0].backward()
    assert all(block.memory.weight_ih.grad is not None for block in m.nano.shared.blocks)

def test_stream():
    m=MicroNexus(32,2,2)
    with torch.no_grad(): m.nano.shared_gate.fill_(.1)
    x=torch.randn(2,9,32)
    y,_=m.nano.context(x)
    a,s=m.nano.context(x[:,:4]);b,s=m.nano.context(x[:,4:],s)
    torch.testing.assert_close(y,torch.cat((a,b),1))

def test_train(tmp_path):
    old=BlockNexus(32,2)
    path=tmp_path/"old.pt"
    torch.save({"model":old.state_dict(),"width":32},path)
    r=run(tmp_path/"out",steps=2,width=32,checkpoint=path)
    assert r["migration"]["inherited_tensors"]==len(old.state_dict())
    assert (tmp_path/"out"/"micro.pt").exists()
