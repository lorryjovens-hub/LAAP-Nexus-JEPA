"""Exact affine equation environment; not a general theorem prover."""
from dataclasses import dataclass
from enum import IntEnum
from fractions import Fraction as Q


class Op(IntEnum):
    WAIT=0
    MOVE_X=1
    MOVE_CONST=2
    NORMALIZE=3
    SWAP=4
    NEGATE=5
    ADD_ONE=6
    SUB_ONE=7

@dataclass(frozen=True)
class Equation:
    a: Q
    b: Q
    c: Q
    d: Q
    def __post_init__(self):
        for k in ("a","b","c","d"):
            object.__setattr__(self,k,Q(getattr(self,k)))
    def solution(self):
        if self.a==self.c:
            return ("all" if self.b==self.d else "none",None)
        return ("unique",(self.d-self.b)/(self.a-self.c))
    def solved(self):
        return self.a==1 and self.b==0 and self.c==0

def step(s,op):
    a,b,c,d=s.a,s.b,s.c,s.d
    op=Op(op)
    if op==Op.MOVE_X: return Equation(a-c,b,0,d)
    if op==Op.MOVE_CONST: return Equation(a,0,c,d-b)
    if op==Op.NORMALIZE and a!=0: return Equation(1,b/a,c/a,d/a)
    if op==Op.SWAP: return Equation(c,d,a,b)
    if op==Op.NEGATE: return Equation(-a,-b,-c,-d)
    if op==Op.ADD_ONE: return Equation(a,b+1,c,d+1)
    if op==Op.SUB_ONE: return Equation(a,b-1,c,d-1)
    return s

def verify(initial,ops,claimed):
    s=initial
    for op in ops:
        s=step(s,op)
    return s==claimed and s.solved() and initial.solution()==s.solution()

def solve(initial):
    if initial.solution()[0]!="unique":
        raise ValueError("only unique affine equations supported")
    ops=(Op.MOVE_X,Op.MOVE_CONST,Op.NORMALIZE)
    s=initial
    for op in ops: s=step(s,op)
    if not verify(initial,ops,s): raise AssertionError("invalid certificate")
    return ops,s

def paired(s):
    return tuple(step(s,a) for a in Op)
