"""Exact integer Bellman potentials on a fully enumerated finite directed graph.
Classical consistency certificate; not a theorem-prover or general neural guarantee.
"""

def _validate(edges, goal, h):
    n=len(h)
    if not n or type(goal) is not int or not 0<=goal<n or len(edges)!=n:raise ValueError('invalid graph')
    if any(type(x) is not int or x<0 for x in h):raise ValueError('nonnegative integer potential required')
    if any(type(t) is not int or not 0<=t<n for row in edges for t in row):raise ValueError('invalid edge')


def violations(edges,goal,h):
    _validate(edges,goal,h)
    return int(h[goal]!=0)+sum(h[s]>1+h[t] for s,row in enumerate(edges) for t in row)


def project(edges,goal,h):
    """Largest nonnegative consistent potential bounded above by h with goal zero.
    Unit-cost edges; exhaustive O(VE) relaxation, charged separately from search.
    """
    _validate(edges,goal,h);q=list(h);q[goal]=0;checks=0
    for _ in range(len(q)):
        next_q=q.copy()
        for s,row in enumerate(edges):
            for t in row:
                checks+=1;next_q[s]=min(next_q[s],1+q[t])
        if next_q==q:break
        q=next_q
    if violations(edges,goal,q):raise RuntimeError('certificate failed')
    return q,checks
