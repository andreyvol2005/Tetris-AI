"""Свёрточный DQN с пятью выходами-действиями."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Sequence, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .action_env import N_ACTIONS

@dataclass
class AgentConfig:
    hidden: int = 128
    hidden_layers: int = 3
    lr: float = 1e-4
    gamma: float = 0.99
    conv_channels: Tuple[int, int, int] = (16, 32, 32)
    conv_strides: Tuple[int, int, int] = (1, 2, 1)
    device: str = "auto"

def pick_device(pref):
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")

class ConvActionNetwork(nn.Module):
    def __init__(self, in_channels=5, height=20, width=10, hidden=128,
                 hidden_layers=3, conv_channels=(16,32,32), conv_strides=(1,2,1)):
        super().__init__()
        c1,c2,c3 = conv_channels
        s1,s2,s3 = conv_strides
        self.conv1 = nn.Conv2d(in_channels,c1,3,stride=s1,padding=1)
        self.conv2 = nn.Conv2d(c1,c2,3,stride=s2,padding=1)
        self.conv3 = nn.Conv2d(c2,c3,3,stride=s3,padding=1)
        with torch.no_grad():
            flat = self._conv(torch.zeros(1,in_channels,height,width)).shape[1]
        dims = [flat] + [hidden] * hidden_layers + [N_ACTIONS]
        self.fcs = nn.ModuleList(nn.Linear(dims[i],dims[i+1]) for i in range(len(dims)-1))

    def _conv(self,x):
        x=F.relu(self.conv1(x)); x=F.relu(self.conv2(x)); x=F.relu(self.conv3(x))
        return x.flatten(1)

    def forward_with_activations(self,x):
        conv=[]
        x=F.relu(self.conv1(x)); conv.append(x)
        x=F.relu(self.conv2(x)); conv.append(x)
        x=F.relu(self.conv3(x)); conv.append(x)
        x=x.flatten(1)
        hidden=[]
        for layer in self.fcs[:-1]:
            x=F.relu(layer(x)); hidden.append(x)
        return self.fcs[-1](x),conv,hidden

    def forward(self,x):
        x=self._conv(x)
        for layer in self.fcs[:-1]:
            x=F.relu(layer(x))
        return self.fcs[-1](x)

@dataclass
class NetworkSnapshot:
    chosen_action: int
    output_values: np.ndarray
    hidden_activations: List[np.ndarray] = field(default_factory=list)
    feature_values: np.ndarray = field(default_factory=lambda: np.zeros(0,np.float32))
    dense_weights: List[np.ndarray] = field(default_factory=list)
    action_mask: np.ndarray = field(default_factory=lambda: np.ones(N_ACTIONS,dtype=bool))

class ActionAgent:
    def __init__(self,cfg=None):
        self.cfg=cfg or AgentConfig()
        self.device=pick_device(self.cfg.device)
        self.net=ConvActionNetwork(hidden=self.cfg.hidden,hidden_layers=self.cfg.hidden_layers,
            conv_channels=self.cfg.conv_channels,conv_strides=self.cfg.conv_strides).to(self.device)
        self.target=ConvActionNetwork(hidden=self.cfg.hidden,hidden_layers=self.cfg.hidden_layers,
            conv_channels=self.cfg.conv_channels,conv_strides=self.cfg.conv_strides).to(self.device)
        self.target.load_state_dict(self.net.state_dict()); self.target.eval()
        self.optimizer=torch.optim.Adam(self.net.parameters(),lr=self.cfg.lr)

    @torch.no_grad()
    def q_values(self,state):
        x=torch.as_tensor(np.asarray(state),dtype=torch.float32,device=self.device)
        if x.ndim==3: x=x.unsqueeze(0)
        return self.net(x).cpu().numpy()

    def choose_action(self,state,mask,epsilon=0.0,rng=None):
        rng=rng or np.random.default_rng()
        valid=np.flatnonzero(np.asarray(mask,dtype=bool))
        if not len(valid): return 4
        if rng.random()<epsilon: return int(rng.choice(valid))
        q=self.q_values(state)[0]
        q[~np.asarray(mask,dtype=bool)]=-np.inf
        return int(np.argmax(q))

    @torch.no_grad()
    def snapshot(self,state,mask,chosen):
        x=torch.as_tensor(state[None],dtype=torch.float32,device=self.device)
        q,conv,hidden=self.net.forward_with_activations(x)
        return NetworkSnapshot(chosen_action=int(chosen),output_values=q[0].cpu().numpy(),
            hidden_activations=[v[0].cpu().numpy() for v in hidden],
            feature_values=conv[-1].flatten(1)[0].cpu().numpy(),
            dense_weights=[v.weight.detach().cpu().numpy() for v in self.net.fcs],
            action_mask=np.asarray(mask,dtype=bool))

    def sync_target(self):
        self.target.load_state_dict(self.net.state_dict()); self.target.eval()

    def save(self,path):
        path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
        torch.save({"state_dict":self.net.state_dict(),"cfg":asdict(self.cfg),
                    "state_shape":(5,20,10),"actions":5},path)

    @classmethod
    def load(cls,path,device="auto"):
        data=torch.load(Path(path),map_location="cpu",weights_only=False)
        if data.get("actions") != 5:
            raise ValueError("Этот файл не является пятидействийной моделью. Запустите новое обучение.")
        cfg=AgentConfig(**{k:v for k,v in data.get("cfg",{}).items() if k in AgentConfig.__dataclass_fields__})
        cfg.device=device
        agent=cls(cfg); agent.net.load_state_dict(data["state_dict"])
        agent.target.load_state_dict(data["state_dict"]); agent.target.eval()
        return agent
