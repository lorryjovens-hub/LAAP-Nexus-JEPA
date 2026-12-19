"""Scale experiments on synthetic data; FSDP2 requires CUDA and torch >=2.6."""
import argparse,json,os
from pathlib import Path
import torch
from .neural_bus import CognitiveJoint
from .joint_train import data,unpack

def inventory(width):
    if width<4 or width%4: raise ValueError("width must be divisible by four")
    with torch.device("meta"):
        m=CognitiveJoint(width)
    total=sum(p.numel() for p in m.parameters())
    trainable=sum(p.numel() for p in m.parameters() if p.requires_grad)
    return {"width":width,"total":total,"trainable":trainable,
            "fp32_adam_bytes_lower_bound":4*total+12*trainable}

def run(out,width=64,steps=10,seed=0,resume=False,bf16=False):
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict,set_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard,MixedPrecisionPolicy
    if steps<1 or not torch.cuda.is_available(): raise ValueError("positive steps and CUDA required")
    rank=int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    try:
        device=torch.device("cuda",rank)
        torch.manual_seed(seed)
        mesh=init_device_mesh("cuda",(dist.get_world_size(),))
        m=CognitiveJoint(width).to(device)
        # Keep online and EMA parameters under the same root sharding layout.
        policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16 if bf16 else torch.float32,reduce_dtype=torch.float32)
        fully_shard(m,mesh=mesh,mp_policy=policy)
        opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001)
        out=Path(out)
        config={"width":width,"seed":seed,"world_size":dist.get_world_size(),"bf16":bf16}
        start=0
        if resume:
            meta=json.loads((out/"latest.json").read_text())
            if meta["config"]!=config: raise ValueError("checkpoint configuration mismatch")
            start=meta["step"]
            ms,osd=get_state_dict(m,opt)
            state={"model":ms,"optimizer":osd}
            dcp.load(state,checkpoint_id=str(out/f"step-{start}"))
            set_state_dict(m,opt,model_state_dict=state["model"],optim_state_dict=state["optimizer"])
        elif (out/"latest.json").exists(): raise FileExistsError("use resume")
        if steps<=start: raise ValueError("steps must exceed saved step")
        # Stateless per-rank, per-step sampling permits reproducible data resume.
        ds=data(seed+100,128)
        torch.cuda.reset_peak_memory_stats(device)
        for i in range(start,steps):
            g=torch.Generator().manual_seed(seed+1000+i*dist.get_world_size()+dist.get_rank())
            ids=torch.randint(len(ds),(4,),generator=g)
            batch=tuple(x[ids].to(device) for x in ds.tensors)
            opt.zero_grad(set_to_none=True)
            # Autocast covers synthetic FP32 inputs and mixed precision operations.
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=bf16):
                loss,_=m(*unpack(batch))
            bad=(~torch.isfinite(loss)).int()
            dist.all_reduce(bad)
            if bad.item(): raise FloatingPointError("nonfinite loss")
            loss.backward()
            # FSDP2 DTensor gradients: check local shards before optimizer step.
            bad=torch.zeros((),device=device,dtype=torch.int32)
            for p in m.parameters():
                if p.grad is not None:
                    grad=p.grad.to_local() if hasattr(p.grad,"to_local") else p.grad
                    bad+= (~torch.isfinite(grad).all()).int()
            dist.all_reduce(bad)
            if bad.item(): raise FloatingPointError("nonfinite gradient")
            opt.step()
            m.nano.update_teacher()
        ms,osd=get_state_dict(m,opt)
        dcp.save({"model":ms,"optimizer":osd},checkpoint_id=str(out/f"step-{steps}"))
        peak=torch.tensor(torch.cuda.max_memory_allocated(device),device=device)
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        if dist.get_rank()==0:
            result={"config":config,"step":steps,"peak_allocated_bytes":int(peak),"synthetic":True}
            tmp=out/"latest.tmp"
            tmp.write_text(json.dumps(result,indent=2))
            tmp.replace(out/"latest.json")
            print(json.dumps(result))
        dist.barrier()
    finally:
        dist.destroy_process_group()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--width",type=int,default=64);p.add_argument("--steps",type=int,default=10)
    p.add_argument("--seed",type=int,default=0);p.add_argument("--out",default="runs/scale")
    p.add_argument("--inventory",action="store_true");p.add_argument("--resume",action="store_true")
    p.add_argument("--bf16",action="store_true")
    a=p.parse_args()
    if a.inventory: print(json.dumps(inventory(a.width),indent=2))
    else: run(a.out,a.width,a.steps,a.seed,a.resume,a.bf16)
