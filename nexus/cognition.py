"""Small trainable temporal expert router and goal-conditioned action proposal head."""
import torch
from torch import nn
from torch.nn import functional as F


class TemporalCognition(nn.Module):
    def __init__(self,latent,action,hidden=64,stride=4,experts=3):
        super().__init__()
        if min(latent,action,hidden,stride)<1 or experts<2:raise ValueError('invalid cognition dimensions')
        self.stride,self.action,self.latent=stride,action,latent
        width=latent+stride*action
        self.router=nn.Linear(width,experts)
        self.experts=nn.ModuleList(nn.Sequential(nn.Linear(width,hidden),nn.GELU(),nn.Linear(hidden,latent)) for _ in range(experts))
        self.intent=nn.Sequential(nn.Linear(2*latent,hidden),nn.GELU(),nn.Linear(hidden,stride*action))

    def predict(self,z,actions):
        if actions.shape!=(*z.shape[:-1],self.stride,self.action):raise ValueError('invalid temporal chunk')
        x=torch.cat([z,actions.flatten(-2)],-1);weights=self.router(x).softmax(-1)
        y=torch.stack([e(x) for e in self.experts],-2)
        return (weights.unsqueeze(-1)*y).sum(-2),weights

    def suggest(self,z,goal):
        return self.intent(torch.cat([z,goal],-1)).reshape(*z.shape[:-1],self.stride,self.action)

    def objective(self,z,actions):
        # Goal and state are frozen upstream representations in the staged trainer.
        if z.ndim!=3 or actions.shape!=(z.shape[0],z.shape[1]-1,self.action) or actions.shape[1]<self.stride:raise ValueError('invalid trajectory')
        chunks=actions.unfold(1,self.stride,1).transpose(-1,-2);start=z[:,:-self.stride];target=z[:,self.stride:]
        pred,w=self.predict(start,chunks);intent=self.suggest(start,target)
        load=w.mean((0,1));balance=(load-1/len(self.experts)).square().mean()
        return F.mse_loss(pred,target)+.25*F.mse_loss(intent,chunks)+.1*balance
