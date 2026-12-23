import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    obs_dims: tuple[int, ...] = (16, 12, 10)
    action_dim: int = 2
    latent_dim: int = 8
    private_dim: int = 4
    hidden: int = 64
    horizon: int = 8
    batch_size: int = 64
    train_size: int = 768
    eval_size: int = 256
    steps: int = 300
    lr: float = 0.002
    seed: int = 0
    data_seed: int = 2026
    ema: float = 0.99
    dropout: float = 0.25
    target: str = "online"
    regularizer: str = "both"
    align_weight: float = 0.5
    reg_weight: float = 0.8
    rollout_weight: float = 0.6
    inverse_weight: float = 0.25
    reconstruction_weight: float = 0.1
    decorrelation_weight: float = 0.03
    device: str = "cpu"

    def __post_init__(self):
        if len(self.obs_dims) < 2 or min(self.obs_dims) < 1: raise ValueError("at least two valid feature dimensions required")
        if min(self.action_dim,self.latent_dim,self.private_dim,self.hidden,self.horizon,self.steps,self.train_size,self.eval_size) < 1 or self.batch_size < 2 or self.hidden < 2: raise ValueError("invalid sizes")
        if self.target not in {"online","ema"} or self.regularizer not in {"none","projector","both","sliced"}: raise ValueError("invalid objective variant")
        if not 0 <= self.dropout < 1 or not 0 <= self.ema < 1 or self.lr <= 0: raise ValueError("invalid hyperparameter")
        if min(self.align_weight,self.reg_weight,self.rollout_weight,self.inverse_weight,self.reconstruction_weight,self.decorrelation_weight) < 0: raise ValueError("negative weight")

    @classmethod
    def load(cls, path):
        data=json.loads(Path(path).read_text())
        if "obs_dims" in data: data["obs_dims"]=tuple(data["obs_dims"])
        return cls(**data)
