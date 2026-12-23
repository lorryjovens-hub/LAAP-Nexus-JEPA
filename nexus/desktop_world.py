"""Isolated abstract desktop; no host OS access."""
from dataclasses import dataclass, replace
from enum import IntEnum

import torch


class Action(IntEnum):
    WAIT=0
    OPEN=1
    EDIT=2
    SAVE=3
    CLOSE=4
    DISCARD=5
    FOCUS=6
    BLUR=7

@dataclass(frozen=True)
class Desktop:
    opened: bool=False
    focused: bool=False
    dirty: bool=False
    saved: bool=False
    prompt: bool=False

def step(s,a):
    a=Action(a)
    if s.prompt:
        if a==Action.DISCARD:
            return replace(s,opened=False,focused=False,dirty=False,prompt=False)
        if a==Action.SAVE:
            return replace(s,opened=False,focused=False,dirty=False,saved=True,prompt=False)
        return s
    if a==Action.OPEN and not s.opened:
        return replace(s,opened=True,focused=True)
    if a==Action.FOCUS and s.opened:
        return replace(s,focused=True)
    if a==Action.BLUR:
        return replace(s,focused=False)
    if a==Action.EDIT and s.opened and s.focused:
        return replace(s,dirty=True,saved=False)
    if a==Action.SAVE and s.opened and s.focused and s.dirty:
        return replace(s,dirty=False,saved=True)
    if a==Action.CLOSE and s.opened:
        return replace(s,prompt=True) if s.dirty else replace(s,opened=False,focused=False)
    return s

def observe(s):
    im=torch.zeros(3,32,32)
    if s.opened:
        im[:,4:28,4:28]=.3
    if s.focused:
        im[2,4:7,4:28]=1
    if s.dirty:
        im[0,12:16,8:24]=1
    if s.saved:
        im[1,26:30,26:30]=1
    if s.prompt:
        im[:,10:22,10:22]=.8
    return im

def paired(s):
    return tuple((a,step(s,a)) for a in Action)

def fixture(seed,n=64,t=9):
    g=torch.Generator().manual_seed(seed)
    actions=torch.randint(8,(n,t),generator=g)
    images=[];states=[]
    for row in actions:
        s=Desktop(); ims=[]; ss=[]
        for a in row:
            ims.append(observe(s))
            ss.append([float(s.dirty),float(s.saved)])
            s=step(s,int(a))
        images.append(torch.stack(ims));states.append(ss)
    # Audio and text are constant placeholders, not informative observations.
    return (torch.stack(images),torch.zeros(n,t,640),torch.zeros(n,t,dtype=torch.long),
            torch.nn.functional.one_hot(actions,8).float(),
            torch.arange(t).float().expand(n,-1)*.1,torch.tensor(states))
