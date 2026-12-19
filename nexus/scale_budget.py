"""Find width candidates; this is not a production architecture search."""
import argparse,json
from .scale_train import inventory

def budget(target):
    if target<1: raise ValueError("positive target required")
    lo,hi=1,1
    while inventory(4*hi)["total"]<target:
        hi*=2
    while lo<hi:
        mid=(lo+hi)//2
        if inventory(4*mid)["total"]<target: lo=mid+1
        else: hi=mid
    candidates=[inventory(4*w) for w in sorted({max(1,lo-1),lo})]
    return min(candidates,key=lambda r:abs(r["total"]-target))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--target",type=int,nargs="+",default=[30000000,100000000,300000000,1000000000])
    a=p.parse_args()
    print(json.dumps([{"target":t,**budget(t)} for t in a.target],indent=2))
