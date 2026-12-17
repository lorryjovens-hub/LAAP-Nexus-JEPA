"""Bounded polynomial operator discovery with exact sufficient certificates.
No arbitrary generated Python, no theorem promotion, and no hidden simulator
coefficients in fitting. Certificates describe the fitted map, not reality.
"""
from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import numpy as np

# Fixed dictionary: x, u, x^3, xu, u^3, x^2, u^2, x^2u.
TERMS=((1,0),(0,1),(3,0),(1,1),(0,3),(2,0),(0,2),(2,1))
SCALE=100000

@dataclass(frozen=True)
class Operator:
    terms: tuple[int,...]
    coefficients: tuple[int,...]
    def __post_init__(self):
        if not self.terms or len(self.terms)!=len(self.coefficients) or tuple(sorted(set(self.terms)))!=self.terms:
            raise ValueError('invalid terms')
        if any(type(i) is not int or not 0<=i<len(TERMS) for i in self.terms) or any(type(q) is not int for q in self.coefficients):
            raise ValueError('invalid coefficient encoding')
    def __call__(self,x,u):
        return design(x,u,self.terms) @ (np.asarray(self.coefficients,dtype=float)/SCALE)
    def certificate(self):
        # Triangle inequality on |x|,|u| <= 1. Exact rational arithmetic.
        box=sum((Fraction(abs(q),SCALE) for q in self.coefficients),Fraction(0))
        lipschitz=sum((Fraction(abs(q)*TERMS[i][0],SCALE) for i,q in zip(self.terms,self.coefficients)),Fraction(0))
        return dict(box_bound=str(box),state_lipschitz_bound=str(lipschitz),accepted=box<=1 and lipschitz<=Fraction(19,20))


    def refined_certificate(self, cells=8):
        """Exact interval enclosure on a rational grid; sufficient, not necessary."""
        if type(cells) is not int or not 1<=cells<=32:raise ValueError('invalid grid')
        def power(lo,hi,n):
            if n==0:return Fraction(1),Fraction(1)
            a,b=lo**n,hi**n
            return (Fraction(0) if n%2==0 and lo<=0<=hi else min(a,b),max(a,b))
        def bounds(x,u,derivative):
            lo=hi=Fraction(0)
            for i,q in zip(self.terms,self.coefficients):
                a,b=TERMS[i]
                if derivative and not a:continue
                c=Fraction(q*(a if derivative else 1),SCALE)
                l,h=power(*x,a-int(derivative));m,n=power(*u,b)
                v=[c*l*m,c*l*n,c*h*m,c*h*n];lo+=min(v);hi+=max(v)
            return max(abs(lo),abs(hi))
        intervals=[(Fraction(-1)+Fraction(2*i,cells),Fraction(-1)+Fraction(2*(i+1),cells)) for i in range(cells)]
        box=lip=Fraction(0)
        for x in intervals:
            for u in intervals:
                box=max(box,bounds(x,u,False));lip=max(lip,bounds(x,u,True))
        return dict(box_bound=str(box),state_lipschitz_bound=str(lip),accepted=box<=1 and lip<=Fraction(19,20),cells=cells*cells)


def design(x,u,terms):
    x,u=np.broadcast_arrays(np.asarray(x,dtype=float),np.asarray(u,dtype=float))
    if not np.isfinite(x).all() or not np.isfinite(u).all(): raise ValueError('nonfinite input')
    return np.stack([x**TERMS[i][0]*u**TERMS[i][1] for i in terms],axis=-1)


def fit(x,u,y,terms,ridge=.0001):
    a=design(x,u,terms);y=np.asarray(y,dtype=float)
    if a.ndim!=2 or len(a)<1 or y.shape!=(len(a),) or not np.isfinite(y).all() or not np.isfinite(ridge) or ridge<=0:raise ValueError('invalid fit')
    q=np.linalg.solve(a.T@a+ridge*np.eye(a.shape[-1]),a.T@y)
    return Operator(tuple(terms),tuple(int(round(v*SCALE)) for v in q))


def rollout(op,initial,actions):
    x=np.asarray(initial,dtype=float);actions=np.asarray(actions,dtype=float)
    if x.ndim!=1 or actions.ndim!=2 or actions.shape[0]!=len(x) or actions.shape[1]<1:raise ValueError('invalid rollout')
    states=[]
    for u in actions.T:
        with np.errstate(over='ignore',invalid='ignore'):
            x=op(x,u)
        if not np.isfinite(x).all() or np.abs(x).max()>1e6: return None
        states.append(x)
    return np.stack(states,axis=1)


def loss(op,initial,actions,target):
    pred=rollout(op,initial,actions)
    return float(np.mean((pred-target)**2)) if pred is not None else float('inf')


def discover(train,validation,penalty=.00002):
    """Enumerate 22 structures: x,u and at most two extra monomials.
    Fit only on training points; rank by held-out rollout MSE + size penalty.
    Separate unconstrained and certified selection. Safe constant-zero fallback.
    """
    x,u,y=train; initial,actions,target=validation
    if not np.isfinite(penalty) or penalty<0:raise ValueError('invalid penalty')
    candidates=[]
    for n in range(3):
        for extra in combinations(range(2,len(TERMS)),n):
            op=fit(x,u,y,(0,1)+extra);score=loss(op,initial,actions,target)+penalty*len(op.terms)
            candidates.append((score,op))
    candidates.sort(key=lambda p:(p[0],p[1].terms))
    certified=[p for p in candidates if p[1].certificate()['accepted']]
    refined=[p for p in candidates if p[1].refined_certificate()['accepted']]
    fallback=Operator((0,1),(0,0))
    return {'selected':candidates[0][1],'certified':certified[0][1] if certified else fallback,'refined':refined[0][1] if refined else fallback,'refined_fallback':not bool(refined),'refined_accepted':len(refined),'fallback':not bool(certified),'candidates':len(candidates),'accepted':len(certified)}
