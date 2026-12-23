"""Trainable image, waveform and token adapters. Inputs are synchronized windows.
No pretrained tokenizer or production media ingestion is bundled.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .model import Nexus
from .objectives import var_cov


class RawNexus(nn.Module):
    def __init__(self,c,vocab=512):
        super().__init__()
        if len(c.obs_dims)!=3 or c.target!='online' or vocab<2: raise ValueError('requires three views and online targets')
        self.core=Nexus(c);self.vocab=vocab
        self.vision=nn.Sequential(nn.Conv2d(3,16,3,padding=1),nn.GELU(),nn.Conv2d(16,32,3,stride=2,padding=1),nn.GELU(),nn.AdaptiveAvgPool2d((2,2)),nn.Flatten(),nn.Linear(128,c.obs_dims[0]))
        self.audio=nn.Sequential(nn.Conv1d(1,16,5,padding=2),nn.GELU(),nn.Conv1d(16,32,5,stride=2,padding=2),nn.GELU(),nn.AdaptiveAvgPool1d(4),nn.Flatten(),nn.Linear(128,c.obs_dims[1]))
        self.text=nn.Embedding(vocab,c.obs_dims[2],padding_idx=0)

    def features(self,image,audio,tokens):
        if image.ndim!=5 or audio.ndim!=3 or tokens.ndim!=3 or image.shape[2]!=3: raise ValueError('expected [B,T,3,H,W], [B,T,N], [B,T,L]')
        b,t=image.shape[:2]
        if audio.shape[:2]!=(b,t) or tokens.shape[:2]!=(b,t) or min(image.shape[3:])<2 or audio.shape[-1]<4 or tokens.shape[-1]<1: raise ValueError('window shape mismatch')
        if tokens.dtype!=torch.long or (tokens<0).any() or (tokens>=self.vocab).any(): raise ValueError('invalid tokens')
        if not torch.isfinite(image).all() or not torch.isfinite(audio).all(): raise ValueError('nonfinite media')
        v=self.vision(image.flatten(0,1)).reshape(b,t,-1);a=self.audio(audio.flatten(0,1).unsqueeze(1)).reshape(b,t,-1)
        mask=tokens.ne(0)
        text_feat=(self.text(tokens)*mask.unsqueeze(-1)).sum(-2)/mask.sum(-1,keepdim=True).clamp_min(1)
        return v,a,text_feat

    def encode(self,image,audio,tokens,available):
        feats=self.features(image,audio,tokens); views=self.core.encode(feats)
        if available.dtype!=torch.bool: raise ValueError('availability must be bool')
        if (available[...,2]&~tokens.ne(0).any(-1)).any(): raise ValueError('present text has no tokens')
        return self.core.fuse([v[1] for v in views],available),views

    def objective(self,image,audio,tokens,available,actions):
        z,views=self.encode(image,audio,tokens,available)
        if actions.shape!=(z.shape[0],z.shape[1]-1,self.core.config.action_dim): raise ValueError('action shape mismatch')
        pred=self.core.step(z[:,:-1],actions)
        total=F.mse_loss(pred,z[:,1:])+.25*F.mse_loss(self.core.rollout(z[:,0],actions),z[:,1:])
        for i,(h,s,_p) in enumerate(views):
            valid=available[...,i]; h,s=h[valid],s[valid]
            if len(s)<2: raise ValueError('need at least two observations of each modality in training batch')
            total=total+(.5*F.mse_loss(s,z[valid])+.5*var_cov(s)+.15*var_cov(h))/len(views)
        return total
