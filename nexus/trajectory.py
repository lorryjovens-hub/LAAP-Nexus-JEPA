"""Typed offline trajectory projection. Claims are not authenticated evidence."""
import hashlib,json,re,random
import torch
from torch.nn.functional import one_hot
from .lctf import GOALS,APPROVAL,RECEIPTS,ACTIONS

VERIFICATION=("none","passed","failed","unknown")
POLICY=ACTIONS+("verify",)
FEATURES=21
ID=re.compile(r"[a-f0-9]{64}")
def opaque(value):
    return isinstance(value,str) and ID.fullmatch(value) is not None

def compile_episode(ep):
    keys={"schema","source","training_allowed","lineage","episode","events"}
    if set(ep)!=keys or ep["schema"]!="lctf-2" or ep["source"] not in ("synthetic","authorized_export") or ep["training_allowed"] is not True:
        raise ValueError("unsupported or non-consented source")
    if not opaque(ep["lineage"]) or not opaque(ep["episode"]):
        raise ValueError("expected opaque lineage and episode IDs")
    rows=ep["events"]
    if not isinstance(rows,list) or len(rows)!=5: raise ValueError("five ordered phases required")
    vec=[]
    for i,r in enumerate(rows):
        if set(r)!={"seq","goal","approval","receipt","verification"} or type(r["seq"]) is not int or r["seq"]!=i:
            raise ValueError("invalid event order or keys")
        g,a,e,v=(r[k] for k in ("goal","approval","receipt","verification"))
        if g not in GOALS or a not in APPROVAL or e not in RECEIPTS or v not in VERIFICATION:
            raise ValueError("invalid enum")
        if (i==0)!=(g!="none") or (i<3 and e!="none") or (i<4 and v!="none"):
            raise ValueError("premature state")
        if (i==0 and a!="none") or (i==1 and a!="pending") or (i>=2 and a not in ("granted","denied")):
            raise ValueError("invalid approval phase")
        # Legacy 16 features + four verification categories + final phase marker.
        pairs=((min(i,3),4),(GOALS.index(g),4),(APPROVAL.index(a),4),(RECEIPTS.index(e),4),(VERIFICATION.index(v),4))
        vec.append(torch.cat([one_hot(torch.tensor(j),n) for j,n in pairs]+[torch.tensor([int(i==4)])]).float())
    goal=rows[0]["goal"];approval=rows[2]["approval"]
    receipt=rows[3]["receipt"];ver=rows[4]["verification"]
    if any(r["approval"]!=approval for r in rows[2:]) or rows[4]["receipt"]!=receipt:
        raise ValueError("state contradiction")
    if (approval=="granted")!=(receipt!="none"):
        raise ValueError("receipt inconsistent with approval")
    if (receipt=="confirmed")!=(ver!="none"):
        raise ValueError("verification requires confirmed execution and explicit verdict")
    after={"confirmed":"verify","failed":"recover","unknown":"reconcile","none":"hold"}[receipt]
    terminal={"passed":"finish","failed":"recover","unknown":"reconcile"}[ver] if receipt=="confirmed" else after
    actions=("plan","request",goal if approval=="granted" else "hold",after,terminal)
    return torch.stack(vec),torch.tensor([POLICY.index(a) for a in actions]),torch.full((5,),GOALS.index(goal)-1,dtype=torch.long)

def digest(s): return hashlib.sha256(s.encode()).hexdigest()

def fixture(seed,n):
    rng=random.Random(seed)
    result=[]
    for i in range(n):
        goal=rng.choice(GOALS[1:]);approval=rng.choice(("granted","denied"))
        receipt=rng.choice(RECEIPTS[1:]) if approval=="granted" else "none"
        ver=rng.choice(VERIFICATION[1:]) if receipt=="confirmed" else "none"
        rows=[dict(seq=j,goal=goal if j==0 else "none",approval=a,receipt=receipt if j>=3 else "none",verification=ver if j==4 else "none") for j,a in enumerate(("none","pending",approval,approval,approval))]
        result.append(dict(schema="lctf-2",source="synthetic",training_allowed=True,lineage=digest(f"synthetic:{seed}:{i//4}"),episode=digest(f"episode:{seed}:{i}"),events=rows))
    return result

def validate_split(train,test):
    if not train or not test: raise ValueError("empty split")
    all_rows=list(train)+list(test)
    compiled=[compile_episode(x) for x in all_rows]
    if len({x["episode"] for x in all_rows})!=len(all_rows):
        raise ValueError("duplicate episode")
    if {x["lineage"] for x in train}&{x["lineage"] for x in test}:
        raise ValueError("lineage leakage")
    return tuple(torch.stack(v) for v in zip(*compiled[:len(train)])),tuple(torch.stack(v) for v in zip(*compiled[len(train):]))

def load_jsonl(path):
    with open(path,encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]
