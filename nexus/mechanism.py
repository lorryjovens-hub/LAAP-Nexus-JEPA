"""Finite-domain mechanism IR and compositional shortest-path certificates.

Only explicit local transition tables are executable. No eval, imported code,
proof claims, or implicit theorem promotion. All actions have unit cost.
"""
from dataclasses import dataclass
from collections import deque
from heapq import heappop, heappush
from itertools import count
import hashlib
import json


@dataclass(frozen=True)
class Operator:
    name: str
    tables: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class Mechanism:
    sizes: tuple[int, ...]
    operators: tuple[Operator, ...]

    def __post_init__(self):
        if not self.sizes or any(type(n) is not int or n < 2 for n in self.sizes):
            raise ValueError('invalid domains')
        if not self.operators or len({a.name for a in self.operators}) != len(self.operators):
            raise ValueError('missing or duplicate operators')
        for a in self.operators:
            if not isinstance(a.name, str) or not a.name or len(a.tables) != len(self.sizes):
                raise ValueError('invalid operator')
            for n, t in zip(self.sizes, a.tables):
                if len(t) != n or any(type(v) is not int or not -1 <= v < n for v in t):
                    raise ValueError('invalid local transition table')

    @classmethod
    def parse(cls, obj):
        if set(obj) != {'schema_version', 'sizes', 'operators'} or type(obj['schema_version']) is not int or obj['schema_version'] != 1:
            raise ValueError('unsupported IR')
        if any(set(a) != {'name','tables'} for a in obj['operators']):
            raise ValueError('unsupported operator fields')
        return cls(tuple(obj['sizes']), tuple(Operator(a['name'],tuple(tuple(t) for t in a['tables'])) for a in obj['operators']))

    def digest(self):
        return hashlib.sha256(json.dumps({'sizes':self.sizes,'operators':[(a.name,a.tables) for a in self.operators]},separators=(',',':')).encode()).hexdigest()

    def validate_state(self,s):
        if len(s)!=len(self.sizes) or any(type(x) is not int or not 0<=x<n for x,n in zip(s,self.sizes)):
            raise ValueError('invalid state')

    def step(self,s,a):
        self.validate_state(s)
        if type(a) is not int or not 0<=a<len(self.operators): raise ValueError('invalid operator index')
        t=tuple(tab[x] for tab,x in zip(self.operators[a].tables,s))
        return None if -1 in t or t==s else t

    def partition(self):
        # A conservative uniform cost partition: charge 1/k for each factor
        # the operator can change, using a single integer denominator K.
        active=[tuple(any(v>=0 and v!=i for i,v in enumerate(t)) for t in a.tables) for a in self.operators]
        # Per-factor charges 1/K for all active factors, including on actions
        # that happen to touch fewer factors. Integer scaled costs stay exact.
        k=max(1,max(map(sum,active)))
        return k,tuple(tuple(int(x) for x in row) for row in active)


@dataclass(frozen=True)
class Certificate:
    digest: str
    goal: tuple[int, ...]
    denominator: int
    tables: tuple[tuple[int, ...], ...]
    charges: tuple[tuple[int, ...], ...]
    local_edge_checks: int

    def lower(self,s):
        return sum(t[x] for t,x in zip(self.tables,s))//self.denominator


def verify(m,c):
    """Checks only local edges and per-operator cost allocation, not product states."""
    m.validate_state(c.goal)
    k,charges=c.denominator,c.charges
    if c.digest!=m.digest() or type(k) is not int or k<1 or len(c.tables)!=len(m.sizes):return False
    if len(charges)!=len(m.operators) or any(len(row)!=len(m.sizes) or any(type(v) is not int or v not in (0,1) for v in row) or sum(row)>k for row in charges):return False
    for i,(n,h,g) in enumerate(zip(m.sizes,c.tables,c.goal)):
        if len(h)!=n or any(type(v) is not int or v<0 for v in h) or h[g]!=0:return False
        for a,row in zip(m.operators,charges):
            for x,y in enumerate(a.tables[i]):
                if y>=0 and h[x]>row[i]+h[y]:return False
    return all(sum(row)<=k for row in charges)


def compile_certificate(m,goal,priority=None):
    """Reverse 0-1 shortest paths in each relaxed projection, then audit.

    Unreachable projected states use a finite cap (max finite distance + 1),
    which preserves consistency because no finite-distance successor exists.
    """
    m.validate_state(goal);k,charges=m.partition();tables=[];checks=0
    if priority is not None:
        if sorted(priority)!=list(range(len(m.sizes))):raise ValueError('invalid factor order')
        charges=tuple(tuple(int(i==next((j for j in priority if row[j]),-1)) for i in range(len(row))) for row in charges);k=1
    for i,n in enumerate(m.sizes):
        rev=[[] for _ in range(n)]
        for a,row in zip(m.operators,charges):
            for x,y in enumerate(a.tables[i]):
                checks+=1
                if y>=0:rev[y].append((x,row[i]))
        d=[None]*n;d[goal[i]]=0;q=deque([(goal[i],0)])
        while q:
            y,v=q.popleft()
            if d[y]!=v:continue
            for x,w in rev[y]:
                checks+=1;nv=v+w
                if d[x] is None or nv<d[x]:
                    d[x]=nv
                    (q.appendleft if w==0 else q.append)((x,nv))
        cap=max(v for v in d if v is not None)+1
        tables.append(tuple(cap if v is None else v for v in d))
    c=Certificate(m.digest(),tuple(goal),k,tuple(tables),charges,checks)
    if not verify(m,c):raise RuntimeError('certificate audit failed')
    return c


class VerifiedPlanner:
    """Reuse immutable, audited local certificates across queries for one goal."""
    def __init__(self,m,goal,certificate=None):
        m.validate_state(goal);self.mechanism=m;self.goal=tuple(goal)
        certificates=() if certificate is None else certificate if isinstance(certificate,tuple) else (certificate,)
        if any(c.goal!=self.goal or not verify(m,c) for c in certificates):
            raise ValueError('invalid certificate')
        self.certificates=certificates

    def search(self,start,budget):
        return _search(self.mechanism,start,self.goal,budget,self.certificates)


def search(m,start,goal,budget,certificate=None):
    return VerifiedPlanner(m,goal,certificate).search(start,budget)


def _search(m,start,goal,budget,certificates):
    """A* with reopen, per-attempt accounting and exact replay."""
    m.validate_state(start)
    if type(budget) is not int or budget<0:raise ValueError('invalid budget')
    h=lambda s:max((c.lower(s) for c in certificates),default=0)
    start,goal=tuple(start),tuple(goal);serial=count();q=[];heappush(q,(h(start),h(start),next(serial),0,start,()))
    best={start:0};checks=0;expanded=0
    while q:
        _,_,_,g,s,path=heappop(q)
        if g!=best[s]:continue
        if s==goal:
            x=start
            for a in path:x=m.step(x,a)
            if x!=goal:raise RuntimeError('replay failed')
            return {'solved':True,'checks':checks,'expanded':expanded,'length':g}
        expanded+=1
        for a in range(len(m.operators)):
            if checks>=budget:return {'solved':False,'checks':checks,'expanded':expanded,'length':None}
            checks+=1;t=m.step(s,a)
            if t is None or best.get(t,g+2)<=g+1:continue
            best[t]=g+1;hv=h(t);heappush(q,(g+1+hv,hv,next(serial),g+1,t,path+(a,)))
    return {'solved':False,'checks':checks,'expanded':expanded,'length':None}


def arithmetic_ir(n=24,factors=3,coupled=False):
    ident=tuple(range(n)); local=(('inc',tuple((x+1)%n for x in range(n))),('dec',tuple((x-1)%n for x in range(n))),('double',tuple(2*x if 2*x<n else -1 for x in range(n))),('halve',tuple(x//2 if x%2==0 else -1 for x in range(n))))
    ops=[Operator(f'{i}:{name}',tuple(tab if j==i else ident for j in range(factors))) for i in range(factors) for name,tab in local]
    if coupled:ops.append(Operator('all:inc',tuple(local[0][1] for _ in range(factors))))
    return Mechanism((n,)*factors,tuple(ops))
