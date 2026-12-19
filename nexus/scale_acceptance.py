"""FP32 scale acceptance, not a pretraining benchmark. Synthetic episodes only."""
import argparse,json,time
from pathlib import Path
import torch
from .distributed_train import DistributedObjective,TASKS
from .evidence_train import replay
from .trajectory import fixture,validate_split

def run(out,width=512,depth=2,shared_depth=15,steps=2,device="cpu",threads=2,seed=0):
    if steps<2 or threads<1 or width<4 or width%4 or min(depth,shared_depth)<1:
        raise ValueError("invalid scale test configuration")
    if device=="cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/"metrics.json").exists(): raise FileExistsError("fresh output required")
    torch.set_num_threads(threads);torch.manual_seed(seed)
    root=DistributedObjective(width,depth,shared_depth).to(device)
    total=sum(p.numel() for p in root.parameters())
    trainable=sum(p.numel() for p in root.parameters() if p.requires_grad)
    params=[p for p in root.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.0003,foreach=False)
    a,b=validate_split(fixture(seed+300,8),fixture(seed+301,4))
    train=replay(seed+302,a);test=replay(seed+303,b)
    def sync():
        if device=="cuda": torch.cuda.synchronize()
    @torch.no_grad()
    def score():
        root.eval()
        losses=torch.stack([root(test,ids,device) for ids in torch.arange(4).split(1)]).mean(0)
        root.train()
        if not torch.isfinite(losses).all(): raise FloatingPointError("nonfinite evaluation")
        return dict(zip(TASKS,losses.cpu().tolist()))
    before=score()
    probe=root.model.nano.shared.blocks[-1].memory.weight_ih
    gate=root.model.nano.shared_gate
    history=[]
    if device=="cuda": torch.cuda.reset_peak_memory_stats()
    sync();clock=time.perf_counter()
    for i in range(steps):
        ids=torch.tensor([i%8])
        opt.zero_grad(set_to_none=True)
        losses=root(train,ids,device);loss=losses.mean()
        if not torch.isfinite(loss): raise FloatingPointError("nonfinite loss")
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,5,error_if_nonfinite=True,foreach=False)
        # Verify actual task-driven gradient and actual optimizer update, not
        # only parameter allocation or AdamW weight decay.
        if probe.grad is None: raise RuntimeError("shared block disconnected")
        gnorm=float(probe.grad.detach().norm())
        prior=probe.detach().clone()
        opt.step();root.model.nano.update_teacher()
        update=float((probe.detach()-prior).norm())
        history.append(dict(step=i+1,loss=float(loss.detach()),gradient_norm=float(norm),
            shared_block_gradient_norm=gnorm,shared_block_update_norm=update,
            shared_gate=float(gate.detach().item())))
    sync();seconds=time.perf_counter()-clock
    if not any(h["shared_block_gradient_norm"]>0 and h["shared_block_update_norm"]>0 for h in history):
        raise RuntimeError("shared trunk did not learn")
    opt.zero_grad(set_to_none=True)
    after=score()
    result=dict(synthetic=True,device=device,width=width,depth=depth,shared_depth=shared_depth,
        total_parameters=total,trainable_parameters=trainable,steps=steps,
        elapsed_training_seconds=seconds,history=history,before=before,after=after,
        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if device=="cuda" else None,
        regressed_tasks=[k for k in TASKS if after[k]>before[k]+1e-6])
    tmp=out/"metrics.tmp";tmp.write_text(json.dumps(result,indent=2,allow_nan=False));tmp.replace(out/"metrics.json")
    return result

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",required=True);p.add_argument("--width",type=int,default=512)
    p.add_argument("--depth",type=int,default=2);p.add_argument("--shared-depth",type=int,default=15)
    p.add_argument("--steps",type=int,default=2);p.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    p.add_argument("--threads",type=int,default=2);p.add_argument("--seed",type=int,default=0)
    print(json.dumps(run(**vars(p.parse_args())),indent=2))
