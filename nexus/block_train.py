import argparse,json
from pathlib import Path
import torch
from nexus.cognitive_blocks import BlockNexus
from nexus.migrate import inherit
from nexus.fabric_train import synthetic
from nexus.joint_train import data,unpack

def run(checkpoint,out,steps=50,depth=2):
    if steps<1: raise ValueError("positive steps required")
    out=Path(out)
    if (out/"blocks.pt").exists(): raise FileExistsError("fresh output required")
    torch.set_num_threads(1);torch.manual_seed(0)
    meta=torch.load(checkpoint,map_location="cpu",weights_only=True)
    width=meta["width"]
    m=BlockNexus(width,depth)
    report=inherit(m,checkpoint,("blocks.","block_head."))
    # Zero residual head preserves initial snapshot output only if stack is bypassed;
    # instead explicitly train the new path and evaluate regression.
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.0003)
    train=synthetic(10,32);test=synthetic(11,16);replay=data(12,128)
    @torch.no_grad()
    def score():
        return float(torch.stack([m.snapshot_loss(x[None],dt[None]) for x,dt in test]).mean())
    before=score()
    for i in range(steps):
        x,dt=train[i%len(train)]
        ids=torch.randint(128,(4,))
        joint,_=m(*unpack(tuple(v[ids] for v in replay.tensors)))
        loss=joint+m.snapshot_loss(x[None],dt[None])
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        opt.zero_grad();loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True)
        opt.step();m.nano.update_teacher()
    result={"synthetic":True,"steps":steps,"depth":depth,"migration":report,"before":before,"after":score()}
    out.mkdir(parents=True,exist_ok=True)
    torch.save({"model":m.state_dict(),"width":width,"depth":depth,"steps":steps},out/"blocks.pt")
    (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True);p.add_argument("--out",required=True)
    p.add_argument("--steps",type=int,default=50);p.add_argument("--depth",type=int,default=2)
    a=p.parse_args();print(json.dumps(run(a.checkpoint,a.out,a.steps,a.depth),indent=2))
