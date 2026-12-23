import pytest
import torch

from nexus.omni_cpc import OmniCPC
from nexus.omni_train import fixture, run


def inputs():
    media,a,dt=fixture(12,2,4)
    return media,torch.nn.functional.pad(a,(0,0,1,0)),torch.nn.functional.pad(dt,(0,0,1,0))


def test_streaming_chunk_equivalence_and_causality():
    torch.manual_seed(1)
    m=OmniCPC().eval()
    media,a,dt=inputs()
    with torch.no_grad():
        full,last=m(media,a,dt)
        first,h=m(tuple(x[:,:2] for x in media),a[:,:2],dt[:,:2])
        second,h=m(tuple(x[:,2:] for x in media),a[:,2:],dt[:,2:],h)
        torch.testing.assert_close(torch.cat((first,second),1),full)
        torch.testing.assert_close(h,last)
        changed=list(media);changed[0]=changed[0].clone();changed[0][:,2:]+=20
        altered,_=m(tuple(changed),a,dt)
        torch.testing.assert_close(altered[:,:2],full[:,:2])


def test_missing_media_is_inert():
    m=OmniCPC().eval()
    media,a,dt=inputs()
    mask=media[-1].clone();mask[...,0]=False;mask[...,2]=False
    baseline=(*media[:-1],mask)
    changed=(torch.full_like(media[0],float("nan")),media[1],
             torch.full_like(media[2],999),media[3],mask)
    with torch.no_grad():
        torch.testing.assert_close(m(baseline,a,dt)[0],m(changed,a,dt)[0])


def test_teacher_and_gradient():
    m=OmniCPC()
    data=fixture(13,3,4)
    parts=m.losses(*data)
    sum(parts.values()).backward()
    assert all(p.grad is None for p in m.target.parameters())
    assert m.encoder.vision[0].weight.grad.abs().sum()>0
    assert m.encoder.audio[0].weight.grad.abs().sum()>0
    old=next(m.target.parameters()).clone()
    with torch.no_grad():
        next(m.encoder.parameters()).add_(1)
    m.update_teacher(.5)
    torch.testing.assert_close(next(m.target.parameters()),old+.5)


def test_action_blind_control():
    m=OmniCPC(conditioned=False)
    h=torch.randn(2,3,m.width)
    a=torch.ones(2,3,1)
    torch.testing.assert_close(m.predict(h,a,a),m.predict(h,-a,a))


def test_training_smoke(tmp_path):
    rows=run(tmp_path,steps=2)
    assert len(rows)==3
    assert rows[-1]["effect_mae"]>0
    assert (tmp_path/"model.pt").exists()
    assert (tmp_path/"metrics.json").exists()


def test_present_token_must_be_in_vocab():
    m=OmniCPC().eval()
    media,a,dt=fixture(14,2,3)
    token=media[2].clone();token[0,0]=m.vocab
    bad=(media[0],media[1],token,media[3],media[4])
    with pytest.raises(ValueError):
        m.encoder(*bad)
