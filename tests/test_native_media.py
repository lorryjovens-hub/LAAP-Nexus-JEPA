import torch

from nexus.native_media import EventPredictor, NativeMedia


def test_rgb_patches():
    m=NativeMedia()
    assert m.images(torch.randn(2,3,32,48)).shape==(2,6,64)

def test_audio_chunk_equivalence():
    m=NativeMedia()
    x=torch.randn(2,1701)
    full,tail=m.waveform(x)
    carry=None
    parts=[]
    for chunk in x.split(137,dim=1):
        z,carry=m.waveform(chunk,carry)
        parts.append(z)
    torch.testing.assert_close(torch.cat(parts,1),full)
    torch.testing.assert_close(carry,tail)

def test_causal_event_prediction():
    m=EventPredictor().eval()
    z=torch.randn(2,5,64)
    t=torch.arange(5).expand(2,-1).float()
    a=torch.randn(2,5,8)
    d=torch.ones(2,5,1)
    p=m(z,t,a,d)
    z[:,3:]+=10
    torch.testing.assert_close(p[:,:3],m(z,t,a,d)[:,:3])

def test_joint_encoder_gradient():
    m=NativeMedia()
    p=EventPredictor()
    z=torch.cat((m.images(torch.randn(2,3,32,32)),m.waveform(torch.randn(2,640))[0],m.words(torch.ones(2,1,dtype=torch.long)),m.actions(torch.randn(2,1,8))),1)
    t=torch.arange(z.shape[1]).expand(2,-1).float()
    p(m.timed(z,t),t,torch.zeros(2,8,8),torch.ones(2,8,1)).square().mean().backward()
    for layer in (m.vision,m.audio,m.text,m.action):
        assert layer.weight.grad.abs().sum()>0
