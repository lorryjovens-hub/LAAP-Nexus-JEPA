"""Exact arithmetic search and goal-value learning; not Lean proof verification."""
import hashlib
import json
from collections import deque

import torch
from torch import nn
from torch.nn import functional as F

from .potential import project, violations

ACTIONS = ('inc', 'dec', 'double', 'halve')

def step(x, action, limit=63):
    if type(x) is not int or not 0 <= x <= limit or action not in ACTIONS:
        raise ValueError('invalid state/action')
    y = {'inc': x+1, 'dec': x-1, 'double': x*2, 'halve': x//2 if x%2 == 0 else -1}[action]
    return y if 0 <= y <= limit and y != x else None

def distances(goal, limit=63):
    if not 0 <= goal <= limit: raise ValueError('invalid goal')
    dist = {goal: 0}; queue = deque([goal])
    while queue:
        x = queue.popleft()
        for a in ACTIONS:
            y = step(x,a,limit)
            if y is not None and y not in dist:
                dist[y] = dist[x]+1; queue.append(y)
    return dist

def replay(start, goal, actions, limit=63):
    if type(start) is not int or type(goal) is not int or not 0 <= start <= limit or not 0 <= goal <= limit: return False
    x = start
    for a in actions:
        try: x = step(x,a,limit)
        except ValueError: return False
        if x is None: return False
    return x == goal

def feature(x,g):
    return [x/63,g/63,abs(x-g)/63,x%2,g%2]+[(x>>i)&1 for i in range(6)]+[(g>>i)&1 for i in range(6)]

class GoalValue(nn.Module):
    def __init__(self):
        super().__init__(); self.net=nn.Sequential(nn.Linear(17,64),nn.GELU(),nn.Linear(64,64),nn.GELU(),nn.Linear(64,1))
    def forward(self,x): return self.net(x).squeeze(-1)
    @torch.no_grad()
    def rank(self,states,goal): return self(torch.tensor([feature(x,goal) for x in states],dtype=torch.float32)).tolist()

def search(start,goal,score,budget=24):
    """Charge every attempted action, valid or invalid, against the common budget."""
    if not 0<=start<=63 or not 0<=goal<=63 or budget<0: raise ValueError('invalid task')
    if start==goal: return dict(solved=True,checks=0,actions=[])
    frontier=[(start,[])]; seen={start};checks=0
    while frontier and checks<budget:
        ranks=score([x for x,_ in frontier],goal)
        i=min(range(len(frontier)),key=lambda i:(ranks[i],len(frontier[i][1]),i));x,path=frontier.pop(i)
        for a in ACTIONS:
            if checks>=budget:break
            checks+=1;y=step(x,a)
            if y is None or y in seen:continue
            candidate=path+[a]
            if y==goal:return dict(solved=replay(start,goal,candidate),checks=checks,actions=candidate)
            seen.add(y);frontier.append((y,candidate))
    return dict(solved=False,checks=checks,actions=[])

def audit_trace(record,replay_callback):
    """Caller must supply a trusted independent verifier. No verification by metadata."""
    keys={'source_commit','family_id','statement','actions','verifier_id'}
    if not keys<=record.keys() or not all(isinstance(record[k],str) and record[k] for k in keys-{'actions'}):raise ValueError('missing provenance')
    if len(record['source_commit'])!=40 or any(c not in '0123456789abcdef' for c in record['source_commit']):raise ValueError('expected pinned commit')
    if not isinstance(record['actions'],list) or not all(isinstance(a,str) and a for a in record['actions']):raise ValueError('invalid trace')
    canonical=json.dumps({k:record[k] for k in sorted(keys)},sort_keys=True,ensure_ascii=False,separators=(',',':'))
    return {'digest':hashlib.sha256(canonical.encode()).hexdigest(),'replay_passed':replay_callback(json.loads(canonical)) is True,'scope':'caller_verifier_only'}

def experiment(seed,steps=400,budget=24):
    torch.manual_seed(seed);model=GoalValue();g=torch.Generator().manual_seed(seed+10)
    goals=torch.randperm(64,generator=g).tolist();train,test=goals[:48],goals[48:];x=[];y=[]
    for goal in train:
        dist=distances(goal)
        for state in range(64):x.append(feature(state,goal));y.append(dist[state])
    x=torch.tensor(x,dtype=torch.float32);y=torch.tensor(y,dtype=torch.float32);opt=torch.optim.AdamW(model.parameters(),lr=.003)
    for _ in range(steps):
        ids=torch.randint(len(x),(128,),generator=g);opt.zero_grad(set_to_none=True);loss=F.mse_loss(model(x[ids]),y[ids]);loss.backward();opt.step()
    model.eval();results={};tasks=[(s,t) for t in test for s in range(0,64,4) if s!=t];oracle={t:distances(t) for t in test}
    for name,scorer in [('fifo',lambda s,t:[0]*len(s)),('local_distance',lambda s,t:[abs(x-t) for x in s]),('learned_value',model.rank),('oracle',lambda s,t:[oracle[t][x] for x in s])]:
        rows=[search(s,t,scorer,budget) for s,t in tasks];results[name]={'solved':sum(r['solved'] for r in rows),'tasks':len(rows),'mean_checks':sum(r['checks'] for r in rows)/len(rows)}
    edges=[[y for a in ACTIONS if (y:=step(x,a)) is not None] for x in range(64)]
    cert=[]
    for goal in test:
        raw=[max(0,round(x)) for x in model.rank(list(range(64)),goal)];q,checks=project(edges,goal,raw)
        cert.append(dict(goal=goal,raw_violations=violations(edges,goal,raw),projected_violations=violations(edges,goal,q),raw_overestimates=sum(v>oracle[goal][i] for i,v in enumerate(raw)),projected_overestimates=sum(v>oracle[goal][i] for i,v in enumerate(q)),relaxation_checks=checks))
    return {'seed':seed,'steps':steps,'budget':budget,'train_goals':train,'test_goals':test,'results':results,'certificates':cert}
