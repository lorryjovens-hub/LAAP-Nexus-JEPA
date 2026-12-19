"""Explicit same-shape checkpoint migration; never silently discard old weights."""
import torch

def inherit(model,path,allowed_new_prefixes=()):
    checkpoint=torch.load(path,map_location="cpu",weights_only=True)
    old=checkpoint["model"]
    new=model.state_dict()
    unexpected=set(old)-set(new)
    incompatible=[k for k in old.keys() & new.keys() if old[k].shape!=new[k].shape or old[k].dtype!=new[k].dtype]
    missing=set(new)-set(old)
    forbidden=[k for k in missing if not any(k.startswith(p) for p in allowed_new_prefixes)]
    if unexpected or incompatible or forbidden:
        raise ValueError(f"migration rejected: unexpected={sorted(unexpected)}, incompatible={sorted(incompatible)}, missing={sorted(forbidden)}")
    if not old: raise ValueError("empty checkpoint")
    model.load_state_dict(old,strict=False)
    return {"inherited_tensors":len(old),"new_tensors":sorted(missing),
            "inherited_elements":sum(v.numel() for v in old.values())}
