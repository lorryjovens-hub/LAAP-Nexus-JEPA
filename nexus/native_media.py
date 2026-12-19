"""Native media patch encoding and causal event fusion."""
import torch
from torch import nn

class NativeMedia(nn.Module):
    def __init__(self,width=64,patch=16,audio_block=320,vocab=4096):
        super().__init__()
        self.patch=patch
        self.audio_block=audio_block
        self.vision=nn.Conv2d(3,width,patch,stride=patch)
        self.audio=nn.Linear(audio_block,width)
        self.text=nn.Embedding(vocab,width)
        self.action=nn.Linear(8,width)
        self.kind=nn.Embedding(4,width)
        self.position=nn.Linear(2,width)
        self.clock=nn.Linear(1,width)
    def images(self,x):
        if x.ndim!=4 or x.shape[1]!=3 or any(s%self.patch for s in x.shape[-2:]):
            raise ValueError("expected divisible BCHW RGB")
        z=self.vision(x)
        h,w=z.shape[-2:]
        y,x=torch.meshgrid(torch.linspace(-1,1,h,device=z.device,dtype=z.dtype),torch.linspace(-1,1,w,device=z.device,dtype=z.dtype),indexing="ij")
        return z.flatten(2).transpose(1,2)+self.position(torch.stack((y,x),-1).reshape(-1,2))+self.kind.weight[0]
    def waveform(self,x,carry=None):
        if x.ndim!=2:
            raise ValueError("expected batch of mono PCM")
        if carry is not None:
            if carry.ndim!=2 or carry.shape[0]!=x.shape[0] or carry.shape[1]>=self.audio_block:
                raise ValueError("invalid carry")
            x=torch.cat((carry,x),1)
        n=x.shape[1]//self.audio_block
        z=self.audio(x[:,:n*self.audio_block].reshape(x.shape[0],n,self.audio_block))
        return z+self.kind.weight[1],x[:,n*self.audio_block:]
    def words(self,x):
        return self.text(x)+self.kind.weight[2]
    def actions(self,x):
        return self.action(x)+self.kind.weight[3]
    def timed(self,z,seconds):
        if seconds.shape!=z.shape[:2] or not torch.isfinite(seconds).all():
            raise ValueError("invalid timestamps")
        return z+self.clock(seconds.to(z.dtype).unsqueeze(-1))

class EventPredictor(nn.Module):
    def __init__(self,width=64,heads=4):
        super().__init__()
        self.context=nn.TransformerEncoder(nn.TransformerEncoderLayer(width,heads,width*4,dropout=0,batch_first=True),2)
        self.predict=nn.Sequential(nn.Linear(width+9,width*2),nn.GELU(),nn.Linear(width*2,width))
    def forward(self,z,arrival,action,delta):
        if arrival.shape!=z.shape[:2] or not torch.isfinite(arrival).all() or (arrival[:,1:]<arrival[:,:-1]).any():
            raise ValueError("events must be ordered by arrival")
        if action.shape!=(*z.shape[:2],8) or delta.shape!=(*z.shape[:2],1) or not torch.isfinite(action).all() or not torch.isfinite(delta).all() or (delta<0).any():
            raise ValueError("invalid action or horizon")
        n=z.shape[1]
        mask=torch.ones(n,n,dtype=torch.bool,device=z.device).triu(1)
        h=self.context(z,mask=mask)
        return self.predict(torch.cat((h,action,delta),-1))
