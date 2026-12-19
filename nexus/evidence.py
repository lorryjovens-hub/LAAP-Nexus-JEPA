"""Offline affine evidence corpus. Integrity is not proof of publisher identity."""
import hashlib
import json
import re
from fractions import Fraction
from pathlib import Path
import torch
from .math_world import Equation, Op, step, solve, verify

SCHEMA="nexus-affine-evidence-1"
HEX=re.compile(r"[0-9a-f]{64}")
RATIONAL=re.compile(r"-?(?:0|[1-9][0-9]{0,5})(?:/[1-9][0-9]{0,5})?")
MAX_BYTES=8_000_000
MAX_ROWS=4096
MAX_OPS=32

def sha(data):
    return hashlib.sha256(data).hexdigest()

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode()

def rational(x):
    if not isinstance(x,str) or not RATIONAL.fullmatch(x):
        raise ValueError("expected bounded rational string")
    q=Fraction(x)
    if str(q)!=x:
        raise ValueError("noncanonical rational")
    return q

def equation(x):
    if not isinstance(x,list) or len(x)!=4:
        raise ValueError("four coefficients required")
    return Equation(*(rational(v) for v in x))

def coefficients(s):
    return [str(v) for v in (s.a,s.b,s.c,s.d)]

def checked(s):
    for q in (s.a,s.b,s.c,s.d):
        if abs(q.numerator)>999999 or q.denominator>999999 or abs(q)>10000:
            raise ValueError("state exceeds verifier bounds")
    return s

def verify_record(row):
    if not isinstance(row,dict) or set(row)!={"schema","source","training_allowed","lineage","initial","ops","claimed"}:
        raise ValueError("invalid record schema")
    if row["schema"]!=SCHEMA or row["source"] not in ("synthetic","authorized_export") or row["training_allowed"] is not True:
        raise ValueError("unsupported source or authorization")
    if not isinstance(row["lineage"],str) or not HEX.fullmatch(row["lineage"]):
        raise ValueError("invalid lineage")
    s=checked(equation(row["initial"]))
    claimed=checked(equation(row["claimed"]))
    ops=row["ops"]
    if not isinstance(ops,list) or not 1<=len(ops)<=MAX_OPS or any(type(a) is not int or a not in range(8) for a in ops):
        raise ValueError("invalid operations")
    if s.solution()[0]!="unique": raise ValueError("unique equations only")
    initial=s
    states=[s]
    for a in ops:
        s=checked(step(s,Op(a)))
        if s.solution()!=initial.solution(): raise ValueError("solution changed")
        states.append(s)
    if not verify(initial,ops,claimed) or s!=claimed:
        raise ValueError("certificate rejected")
    return tuple(states),str(initial.solution()[1])

def no_duplicates(pairs):
    d={}
    for k,v in pairs:
        if k in d: raise ValueError("duplicate JSON key")
        d[k]=v
    return d

def read_bounded(path,limit):
    with Path(path).open("rb") as f:
        data=f.read(limit+1)
    if len(data)>limit: raise ValueError("file too large")
    return data

def parse(raw):
    return json.loads(raw,object_pairs_hook=no_duplicates,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")))

def read_split(root,name,entry):
    if not isinstance(entry,dict) or set(entry)!={"sha256","rows"} or type(entry["rows"]) is not int or not 1<=entry["rows"]<=MAX_ROWS:
        raise ValueError("invalid manifest entry")
    raw=read_bounded(root/(name+".jsonl"),MAX_BYTES)
    if sha(raw)!=entry["sha256"]: raise ValueError("digest mismatch")
    lines=raw.splitlines()
    if len(lines)!=entry["rows"]: raise ValueError("record count mismatch")
    return [parse(line) for line in lines]

def compile_split(rows):
    lineage=set();solutions=set();records=set();states={}
    sources=set()
    for row in rows:
        trace,solution=verify_record(row)
        rid=sha(canonical(row))
        if rid in records: raise ValueError("duplicate certificate")
        records.add(rid);lineage.add(row["lineage"]);solutions.add(solution);sources.add(row["source"])
        for s in trace:
            states[tuple(coefficients(s))]=s
    x=[];y=[]
    for key,s in sorted(states.items()):
        x.append([float(q) for q in (s.a,s.b,s.c,s.d)])
        targets=[]
        for a in Op:
            v=checked(step(s,a))
            targets.append([float(q) for q in (v.a,v.b,v.c,v.d)])
        y.append(targets)
    if not x: raise ValueError("empty evidence")
    return (torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)),lineage,solutions,sources

def load_bundle(root,allow_authorized=False):
    root=Path(root)
    raw=read_bounded(root/"manifest.json",65536)
    manifest=parse(raw)
    if not isinstance(manifest,dict) or set(manifest)!={"schema","train","eval"} or manifest["schema"]!=SCHEMA:
        raise ValueError("invalid manifest")
    a,la,sa,oa=compile_split(read_split(root,"train",manifest["train"]))
    b,lb,sb,ob=compile_split(read_split(root,"eval",manifest["eval"]))
    if la&lb or sa&sb: raise ValueError("lineage or exact solution leakage")
    if (oa|ob)!={"synthetic"} and not allow_authorized:
        raise ValueError("authorized exports require explicit local opt-in")
    return a,b,{"manifest_sha256":sha(raw),"train_states":len(a[0]),"eval_states":len(b[0]),"sources":sorted(oa|ob)}

def demo_bundle(root,n=32):
    if type(n) is not int or not 2<=n<=128: raise ValueError("invalid demo size")
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    manifest={"schema":SCHEMA}
    for name,sign in (("train",1),("eval",-1)):
        rows=[]
        for i in range(1,n+1):
            target=sign*i
            s=Equation(2,3,1,target+3)
            ops,claimed=solve(s)
            rows.append(dict(schema=SCHEMA,source="synthetic",training_allowed=True,lineage=sha(f"demo:{name}:{i}".encode()),
                initial=coefficients(s),ops=[int(a) for a in ops],claimed=coefficients(claimed)))
        data=b"".join(canonical(r)+b"\n" for r in rows)
        (root/(name+".jsonl")).write_bytes(data)
        manifest[name]={"sha256":sha(data),"rows":len(rows)}
    (root/"manifest.json").write_bytes(canonical(manifest))
    return root
