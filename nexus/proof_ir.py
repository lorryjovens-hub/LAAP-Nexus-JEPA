"""Candidate proof dependency IR; no formal proof assertion or execution."""
import hashlib
import json
import re
from collections import deque


def compile_dependencies(record):
    """Validate a caller-exported dependency graph and produce a deterministic order.

    References are declarative; actual dependency extraction and Lean replay are
    external responsibilities. This function deliberately cannot grant training rights.
    """
    if set(record) != {'schema_version','source_repository','source_commit','family_id','nodes'} or type(record['schema_version']) is not int or record['schema_version']!=1:
        raise ValueError('invalid proof IR schema')
    if not isinstance(record['source_repository'],str) or not record['source_repository'].startswith('https://') or not isinstance(record['source_commit'],str) or not re.fullmatch('[0-9a-f]{40}',record['source_commit']):
        raise ValueError('pinned provenance required')
    if not isinstance(record['family_id'],str) or not record['family_id'] or not isinstance(record['nodes'],list) or not record['nodes']:
        raise ValueError('missing family or nodes')
    nodes={}
    for node in record['nodes']:
        if set(node)!={'id','kind','statement_sha256','dependencies'} or node['kind'] not in ('assumption','lemma','theorem','operator_candidate'):
            raise ValueError('invalid node')
        ident=node['id'];deps=node['dependencies']
        if not isinstance(ident,str) or not ident or ident in nodes or not isinstance(node['statement_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',node['statement_sha256']) or not isinstance(deps,list) or any(not isinstance(x,str) for x in deps) or len(set(deps))!=len(deps):
            raise ValueError('invalid node fields')
        nodes[ident]=node
    incoming={i:len(n['dependencies']) for i,n in nodes.items()};reverse={i:[] for i in nodes}
    for i,n in nodes.items():
        for dep in n['dependencies']:
            if dep not in nodes:raise ValueError('missing dependency')
            reverse[dep].append(i)
    queue=deque(sorted(i for i,n in incoming.items() if n==0));order=[]
    while queue:
        i=queue.popleft();order.append(i)
        for j in sorted(reverse[i]):
            incoming[j]-=1
            if incoming[j]==0:queue.append(j)
    if len(order)!=len(nodes):raise ValueError('dependency cycle')
    canonical={**record,'nodes':[dict(nodes[i],dependencies=sorted(nodes[i]['dependencies'])) for i in sorted(nodes)]}
    digest=hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    return {'digest':digest,'order':order,'node_count':len(nodes),'edge_count':sum(len(n['dependencies']) for n in nodes.values()),'evidence_status':'declared_dependencies_unverified','training_allowed':False}
