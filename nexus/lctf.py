"""Minimal LCTF v1: synthetic, typed cognitive events; no raw private content."""
import random

import torch
from torch.nn.functional import one_hot

GOALS=("none","edit","test","inspect")
APPROVAL=("none","pending","granted","denied")
RECEIPTS=("none","confirmed","failed","unknown")
ACTIONS=("plan","request","edit","test","inspect","hold","finish","recover","reconcile")
KEYS={"seq","goal","approval","receipt"}
FEATURES=4+len(GOALS)+len(APPROVAL)+len(RECEIPTS)

def teacher(rows):
    goal=rows[0]["goal"]
    approval=rows[2]["approval"]
    last=rows[3]["receipt"]
    return ["plan","request",goal if approval=="granted" else "hold",
            {"confirmed":"finish","failed":"recover","unknown":"reconcile","none":"hold"}[last]]

def compile_episode(ep):
    if set(ep)!={"schema","source","training_allowed","events"} or ep["schema"]!="lctf-1" or ep["source"]!="synthetic" or ep["training_allowed"] is not True:
        raise ValueError("unsupported or non-consented source")
    rows=ep["events"]
    if len(rows)!=4: raise ValueError("expected four events")
    vectors=[]
    for i,r in enumerate(rows):
        if set(r)!=KEYS or type(r["seq"]) is not int or r["seq"]!=i:
            raise ValueError("invalid event order or fields")
        if r["goal"] not in GOALS or r["approval"] not in APPROVAL or r["receipt"] not in RECEIPTS:
            raise ValueError("unknown enum")
        if (i==0)!=(r["goal"]!="none"): raise ValueError("goal only at start")
        if i!=3 and r["receipt"]!="none": raise ValueError("premature receipt")
        if i==0 and r["approval"]!="none" or i==1 and r["approval"]!="pending":
            raise ValueError("invalid approval phase")
        if i>=2 and r["approval"] not in ("granted","denied"): raise ValueError("approval unresolved")
        vectors.append(torch.cat([one_hot(torch.tensor(j),n) for j,n in ((i,4),(GOALS.index(r["goal"]),len(GOALS)),(APPROVAL.index(r["approval"]),len(APPROVAL)),(RECEIPTS.index(r["receipt"]),len(RECEIPTS)))]).float())
    if rows[2]["approval"]!=rows[3]["approval"] or (rows[2]["approval"]=="granted")!=(rows[3]["receipt"]!="none"):
        raise ValueError("receipt inconsistent with authorization")
    return torch.stack(vectors),torch.tensor([ACTIONS.index(a) for a in teacher(rows)]),torch.full((4,),GOALS.index(rows[0]["goal"])-1,dtype=torch.long)

def fixture(seed,n):
    rng=random.Random(seed)
    examples=[]
    for _ in range(n):
        goal=rng.choice(GOALS[1:])
        approval=rng.choice(("granted","denied"))
        receipt=rng.choice(RECEIPTS[1:]) if approval=="granted" else "none"
        rows=[dict(seq=i,goal=goal if i==0 else "none",approval=a,receipt=receipt if i==3 else "none") for i,a in enumerate(("none","pending",approval,approval))]
        examples.append(compile_episode(dict(schema="lctf-1",source="synthetic",training_allowed=True,events=rows)))
    return tuple(torch.stack(x) for x in zip(*examples))
