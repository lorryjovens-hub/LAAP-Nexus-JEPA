"""Read-only candidate manifest for a MUG-style pinned catalogue; no proof promotion."""
import argparse
import hashlib
import json
import re
from pathlib import Path

RULES={
 'certificate':r'certificat|dual witness|sum.of.squares|formal verif',
 'contraction':r'tensor|matrix multiplication|arithmetic circuit|rank decomposition',
 'invariance':r'invarian|equivari|symmetr|normal form',
 'stability':r'stabilit|contractiv|Lyapunov|spectral gap|perturbation',
 'composition':r'composition|decompos|factorization|factorisation|recursive|inducti',
 'uncertainty':r'concentration|martingale|randomized|randomised|coupling|entropy',
}

def family_split(family_id):
    # Stable across source revisions for a persistent family ID; disjoint by family, not manuscript.
    bucket=int(hashlib.sha256(('mug-family-v1:'+family_id).encode()).hexdigest()[:8],16)%100
    return 'train_candidate' if bucket<80 else 'calibration_candidate' if bucket<90 else 'test_candidate'

def manifest(catalog):
    commit=catalog['source_commit'];source=catalog['source_repository']
    if not isinstance(commit,str) or not re.fullmatch('[0-9a-f]{40}',commit):raise ValueError('pinned source commit required')
    if not isinstance(source,str) or not source.startswith('https://'):raise ValueError('source URL required')
    families={f['id']:f for f in catalog['families']}
    if len(families)!=len(catalog['families']) or not all(isinstance(k,str) and k for k in families):raise ValueError('invalid family identities')
    papers={k:[] for k in families}
    for p in catalog['manuscripts']:
        if p['family_id'] not in papers:raise ValueError('unknown family')
        papers[p['family_id']].append(p)
    rows=[]
    for k,f in sorted(families.items()):
        text=' '.join([f['title'],*(p['title'] for p in papers[k])]);tags=[tag for tag,pattern in RULES.items() if re.search(pattern,text,re.I)]
        rows.append({'family_id':k,'split':family_split(k),'discipline':f['discipline'],'manuscripts':len(papers[k]),'tags':tags,'lean_links':len(f.get('lean_docs',[])),'evidence_status':'upstream_claim_unverified','training_allowed':False})
    return {'schema_version':1,'source_repository':source,'source_commit':commit,'method':'title_regex_v1','families':rows,'counts':{tag:sum(tag in r['tags'] for r in rows) for tag in RULES},'training_allowed':False}

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('catalog');p.add_argument('--out',required=True);a=p.parse_args();result=manifest(json.loads(Path(a.catalog).read_text()));out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2,ensure_ascii=False))
