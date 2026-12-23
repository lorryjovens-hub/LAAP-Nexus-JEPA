import math
from fractions import Fraction

import pytest

from nexus.math_train import train
from nexus.math_world import Equation, Op, paired, solve, step, verify


def test_invariants():
    for s in (Equation(2,3,5,7),Equation(0,1,0,1),Equation(0,1,0,2)):
        assert all(q.solution()==s.solution() for q in paired(s))

def test_certificate():
    s=Equation(2,3,5,7)
    ops,end=solve(s)
    assert end.d==Fraction(-4,3)
    assert verify(s,ops,end)
    assert not verify(s,ops,Equation(1,0,0,9))
    assert not verify(s,[Op.WAIT],end)

def test_degenerate():
    with pytest.raises(ValueError): solve(Equation(1,2,1,2))
    assert step(Equation(0,1,2,3),Op.NORMALIZE)==Equation(0,1,2,3)

def test_train():
    m,metrics=train(2)
    assert all(math.isfinite(x) for x in metrics.values())
    assert all(p.grad is None for p in m.teacher.parameters())
