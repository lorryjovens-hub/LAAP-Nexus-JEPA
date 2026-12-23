"""V0.6 synthetic memory and goal-value studies."""
import argparse
import json
from pathlib import Path

import torch

from .memory import experiment as memory
from .science import experiment as science


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True);p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]);p.add_argument('--memory-steps',type=int,default=200);p.add_argument('--value-steps',type=int,default=400);p.add_argument('--budget',type=int,default=24);a=p.parse_args()
    if min(a.memory_steps,a.value_steps,a.budget)<1:raise ValueError('positive experiment settings required')
    torch.set_num_threads(1);out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for seed in a.seeds:
        row={'memory':memory(seed,a.memory_steps),'science':science(seed,a.value_steps,a.budget)};rows.append(row);tmp=out/'results.tmp';tmp.write_text(json.dumps(rows,indent=2,allow_nan=False));tmp.replace(out/'results.json');print(seed,row['memory']['results'],row['science']['results'],flush=True)
if __name__=='__main__':main()
