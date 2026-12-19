"""Experimental FSDP2 trainer, synthetic data only; launch with torchrun."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from torch import nn
import torch.distributed as dist

from .continual import VerifiedMicro
from .evidence_train import replay
from .trajectory import fixture,validate_split
from .micro_train import task_objectives
from .evidence import load_bundle

TASKS=("media","desktop","math","executive","snapshot","self","body")

class DistributedObjective(nn.Module):
    def __init__(self,width,depth,shared_depth,checkpoint=None):
        super().__init__()
        self.model=VerifiedMicro(width,depth,shared_depth)
        if checkpoint:
            state=torch.load(checkpoint,map_location="cpu",weights_only=True)
            self.model.load_state_dict(state["model"],strict=True)
        # FSDP2 rejects zero-dimensional parameters. Only this explicitly named
        # scalar is reshaped, preserving value and broadcasting semantics.
        gate=self.model.nano.shared_gate
        if gate.ndim!=0: raise ValueError("unexpected gate shape")
        self.model.nano.shared_gate=nn.Parameter(gate.detach().reshape(1).clone())
        self.model.nano.moe.static_gradients=True
        if any(p.ndim==0 for p in self.parameters()):
            raise ValueError("unexpected scalar parameter")
    def forward(self,sets,ids,device,math_batch=None):
        losses,_=task_objectives(self.model,sets,ids,device,math_batch)
        return torch.stack([x.float() for x in losses])

def shard_model(root,mesh,bf16=False,activation_checkpointing=False):
    from torch.distributed.fsdp import fully_shard,MixedPrecisionPolicy
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
    # All custom model methods execute inside the root forward hook.
    # Child blocks are invoked via Module.__call__, never direct .forward().
    policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16 if bf16 else None,
                               reduce_dtype=torch.float32,cast_forward_inputs=False)
    groups=0
    for stack in (root.model.nano.shared,root.model.blocks):
        for i,block in enumerate(stack.blocks):
            if activation_checkpointing:
                block=checkpoint_wrapper(block)
                stack.blocks[i]=block
            fully_shard(block,mesh=mesh,mp_policy=policy,reshard_after_forward=True)
            groups+=1
    # Root owns media/EMA pairs and remaining recurrent/decoder parameters.
    fully_shard(root,mesh=mesh,mp_policy=policy,reshard_after_forward=False)
    return groups+1

def local_gradient(p):
    g=p.grad
    if g is None: return None
    if not hasattr(g,"to_local"): raise RuntimeError("unexpected unsharded gradient")
    return g.to_local()

@torch.no_grad()
def clip_shards(root,device,limit=5.):
    # One-dimensional mesh, unique shards. Do not use this with replicated
    # parameters or a hybrid mesh without changing the norm reduction.
    sq=torch.zeros((),device=device,dtype=torch.float32)
    for p in root.parameters():
        g=local_gradient(p)
        if g is not None: sq+=g.float().square().sum()
    dist.all_reduce(sq)
    norm=sq.sqrt()
    if not torch.isfinite(norm).item(): raise FloatingPointError("nonfinite global gradient")
    scale=(limit/norm.clamp_min(1e-12)).clamp_max(1)
    for p in root.parameters():
        g=local_gradient(p)
        if g is not None: g.mul_(scale.to(g.dtype))
    return float(norm)

def collective_error(message):
    # Broadcast rank-zero filesystem/config errors before entering collectives.
    result=[message]
    dist.broadcast_object_list(result,src=0)
    if result[0]: raise RuntimeError(result[0])

def run(out,steps=10,width=64,depth=2,shared_depth=2,seed=0,batch_size=2,
        device_type="cpu",bf16=False,activation_checkpointing=False,
        resume=False,checkpoint=None,bundle=None,save_every=5):
    if steps<1 or save_every<1 or not 1<=batch_size<=16 or width<4 or width%4 or min(depth,shared_depth)<1:
        raise ValueError("invalid configuration")
    if resume and checkpoint: raise ValueError("resume and checkpoint are exclusive")
    if bf16 and device_type!="cuda": raise ValueError("BF16 is CUDA-only in this trainer")
    if device_type=="cuda":
        if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
        local=int(os.environ["LOCAL_RANK"]);torch.cuda.set_device(local)
        device=torch.device("cuda",local)
        if bf16 and not torch.cuda.is_bf16_supported(): raise RuntimeError("BF16 unsupported")
    elif device_type=="cpu": device=torch.device("cpu")
    else: raise ValueError("unsupported device")
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import get_state_dict,set_state_dict
    from torch.distributed.device_mesh import init_device_mesh
    torch.set_num_threads(1)
    dist.init_process_group("nccl" if device_type=="cuda" else "gloo")
    try:
        rank=dist.get_rank();world=dist.get_world_size()
        mesh=init_device_mesh(device_type,(world,))
        a,b=validate_split(fixture(seed+300,64),fixture(seed+301,32))
        train=replay(seed+302,a);test=replay(seed+303,b)
        train_math=eval_math=None;manifest=None
        if bundle:
            train_math,eval_math,manifest=load_bundle(bundle) # synthetic only
        config=dict(width=width,depth=depth,shared_depth=shared_depth,seed=seed,
            batch_size=batch_size,world_size=world,device=device_type,bf16=bf16,
            activation_checkpointing=activation_checkpointing,manifest=manifest,
            torch_version=str(torch.__version__))
        out=Path(out);latest=out/"latest.json"
        error=None
        if rank==0:
            try:
                out.mkdir(parents=True,exist_ok=True)
                if latest.exists()!=resume: raise ValueError("checkpoint existence must match resume")
                if resume:
                    meta=json.loads(latest.read_text())
                    if meta["config"]!=config or steps<=meta["step"]: raise ValueError("resume configuration/step mismatch")
                else: meta={"step":0}
            except Exception as exc: error=str(exc);meta=None
        else: meta=None
        collective_error(error)
        packet=[meta];dist.broadcast_object_list(packet,src=0);start=packet[0]["step"]
        torch.manual_seed(seed)
        root=DistributedObjective(width,depth,shared_depth,checkpoint)
        # FSDP2 moves CPU parameters to mesh device when sharding.
        groups=shard_model(root,mesh,bf16,activation_checkpointing)
        opt=torch.optim.AdamW([p for p in root.parameters() if p.requires_grad],lr=.0003)
        if resume:
            ms,osd=get_state_dict(root,opt)
            state={"model":ms,"optimizer":osd}
            dcp.load(state,checkpoint_id=str(out/f"step-{start}"))
            set_state_dict(root,opt,model_state_dict=state["model"],optim_state_dict=state["optimizer"])
        def batch_math(data,ids):
            return None if data is None else tuple(x[ids] for x in data)
        @torch.no_grad()
        def score():
            root.eval()
            # Same number of forwards on every rank; avoid uneven collective calls.
            totals=torch.zeros(7,device=device)
            for ids in torch.arange(32).split(batch_size):
                mid=ids%len(eval_math[0]) if eval_math is not None else None
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=bf16):
                    losses=root(test,ids,device,batch_math(eval_math,mid))
                totals+=losses.detach()*len(ids)/32
            dist.all_reduce(totals);totals/=world
            root.train()
            return dict(zip(TASKS,totals.cpu().tolist()))
        before=score()
        if device_type=="cuda":
            torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(device)
        dist.barrier();clock=time.perf_counter()
        elapsed=0.;norm=0.
        for i in range(start,steps):
            g=torch.Generator().manual_seed(seed+1000+i*world+rank)
            ids=torch.randint(64,(batch_size,),generator=g)
            mid=torch.randint(len(train_math[0]),(batch_size,),generator=g) if train_math is not None else None
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=bf16):
                losses=root(train,ids,device,batch_math(train_math,mid))
                loss=losses.mean()
            bad=(~torch.isfinite(loss)).to(torch.int32);dist.all_reduce(bad)
            if bad.item(): raise FloatingPointError("nonfinite joint loss")
            loss.backward();norm=clip_shards(root,device)
            opt.step()
            # Frozen EMA and online weights share identical root shard layouts.
            root.model.nano.update_teacher()
            if (i+1)%save_every==0 or i+1==steps:
                if device_type=="cuda": torch.cuda.synchronize()
                elapsed+=time.perf_counter()-clock
                target=out/f"step-{i+1}"
                error=None
                if rank==0 and target.exists(): error="checkpoint directory exists; choose fresh output or remove uncommitted checkpoint"
                collective_error(error)
                ms,osd=get_state_dict(root,opt)
                dcp.save({"model":ms,"optimizer":osd},checkpoint_id=str(target))
                error=None
                if rank==0:
                    try:
                        tmp=out/"latest.tmp"
                        tmp.write_text(json.dumps({"config":config,"step":i+1},allow_nan=False))
                        tmp.replace(latest)
                    except Exception as exc: error=str(exc)
                collective_error(error)
                dist.barrier();clock=time.perf_counter()
        after=score()
        peak=torch.tensor(torch.cuda.max_memory_allocated(device) if device_type=="cuda" else 0,device=device)
        dist.all_reduce(peak,op=dist.ReduceOp.MAX)
        duration=torch.tensor(elapsed,device=device,dtype=torch.float64);dist.all_reduce(duration,op=dist.ReduceOp.MAX)
        result=dict(config=config,synthetic=True,start=start,step=steps,shard_groups=groups,
            before=before,after=after,last_gradient_norm=norm,
            peak_allocated_bytes=int(peak) if device_type=="cuda" else None,
            training_seconds=float(duration),episodes_per_second=(steps-start)*batch_size*world/max(float(duration),1e-9))
        error=None
        if rank==0:
            try:
                (out/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False))
                print(json.dumps(result,indent=2),flush=True)
            except Exception as exc: error=str(exc)
        collective_error(error)
        return result
    finally:
        dist.destroy_process_group()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--steps",type=int,default=10)
    p.add_argument("--width",type=int,default=64);p.add_argument("--depth",type=int,default=2)
    p.add_argument("--shared-depth",type=int,default=2);p.add_argument("--seed",type=int,default=0)
    p.add_argument("--batch-size",type=int,default=2);p.add_argument("--device-type",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--bf16",action="store_true");p.add_argument("--activation-checkpointing",action="store_true")
    p.add_argument("--resume",action="store_true");p.add_argument("--checkpoint");p.add_argument("--bundle")
    p.add_argument("--save-every",type=int,default=5)
    run(**vars(p.parse_args()))
