"""Afterstate-агент для тетриса: свёрточная сеть + три скрытых слоя.

Архитектура повторяет агента «Змейки»: три свёртки 3×3 и три полносвязных
слоя по 128 нейронов. Отличие — вход 5×20×10 (доска после укладки) и один
выход: ценность получившейся позиции. Чтобы выбрать ход, агент оценивает
так все допустимые укладки (4 поворота × 10 колонок) и берёт максимум.
"""

from __future__ import annotations

import random
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .expert import PlacementEval, apply_placement
from .game import COLS, N_ACTIONS, ROWS, TetrisGame
from .state import AFTERSTATE_CHANNELS, AFTERSTATE_SHAPE, encode_afterstate


@dataclass
class AgentConfig:
    """Гиперпараметры сети и обучения."""

    hidden: int = 128
    hidden_layers: int = 3
    lr: float = 1e-4
    batch_size: int = 256
    gamma: float = 0.99
    conv_channels: Tuple[int, int, int] = (16, 32, 32)
    # Вход 20×10: второй слой уменьшает карту, третий — сохраняет 10×5.
    conv_strides: Tuple[int, int, int] = (1, 2, 1)
    seed: int = 0
    device: str = "auto"


def _pick_device(pref: str) -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ConvValueNetwork(nn.Module):
    """Свёрточная сеть 5×20×10 → одно число (ценность позиции)."""

    def __init__(self, in_channels: int, height: int, width: int, hidden: int,
                 hidden_layers: int = 3,
                 conv_channels: Sequence[int] = (16, 32, 32),
                 conv_strides: Sequence[int] = (1, 2, 1)):
        super().__init__()
        if hidden_layers < 1:
            raise ValueError("hidden_layers должен быть >= 1")
        c1, c2, c3 = conv_channels
        s1, s2, s3 = conv_strides
        self.in_channels = in_channels
        self.height = height
        self.width = width
        self.hidden = hidden
        self.hidden_layers = hidden_layers
        self.conv1 = nn.Conv2d(in_channels, c1, 3, stride=s1, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, stride=s2, padding=1)
        self.conv3 = nn.Conv2d(c2, c3, 3, stride=s3, padding=1)

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, height, width)
            flat = int(self._conv_forward(dummy).numel())

        dims = [flat] + [hidden] * hidden_layers + [1]
        self.fcs = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
        )

    def _conv_forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return x.flatten(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self._conv_forward(x)
        for layer in self.fcs[:-1]:
            x = F.relu(layer(x))
        return self.fcs[-1](x)

    def forward_with_activations(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, List[torch.Tensor], List[torch.Tensor]]:
        conv_acts: List[torch.Tensor] = []
        x = F.relu(self.conv1(x))
        conv_acts.append(x)
        x = F.relu(self.conv2(x))
        conv_acts.append(x)
        x = F.relu(self.conv3(x))
        conv_acts.append(x)
        x = x.flatten(1)
        fc_acts: List[torch.Tensor] = []
        for layer in self.fcs[:-1]:
            x = F.relu(layer(x))
            fc_acts.append(x)
        return self.fcs[-1](x), conv_acts, fc_acts


@dataclass
class NetworkSnapshot:
    """Всё, что нужно панели визуализации для одного кадра."""

    chosen_action: int
    output_values: np.ndarray
    input_values: np.ndarray
    action_mask: np.ndarray = field(
        default_factory=lambda: np.ones(N_ACTIONS, dtype=bool)
    )
    valid_mask: np.ndarray = field(
        default_factory=lambda: np.ones(N_ACTIONS, dtype=bool)
    )
    hidden_activations: List[np.ndarray] = field(default_factory=list)
    feature_values: np.ndarray = field(default_factory=lambda: np.zeros(0, np.float32))
    dense_weights: List[np.ndarray] = field(default_factory=list)
    conv_activations: List[np.ndarray] = field(default_factory=list)
    ghost_cells: tuple = ()
    chosen_value: float = 0.0

    @property
    def rotation(self) -> int:
        return self.chosen_action // COLS

    @property
    def column(self) -> int:
        return self.chosen_action % COLS


class AfterstateAgent:
    """Оценивает позиции после укладки и выбирает лучшую из допустимых."""

    def __init__(self, cfg: Optional[AgentConfig] = None):
        self.cfg = cfg or AgentConfig()
        self.state_shape = AFTERSTATE_SHAPE
        self.device = _pick_device(self.cfg.device)
        if self.cfg.seed is not None:
            random.seed(self.cfg.seed)
            np.random.seed(self.cfg.seed)
            torch.manual_seed(self.cfg.seed)
        self.net = self._build().to(self.device)
        self.target = self._build().to(self.device)
        self.target.load_state_dict(self.net.state_dict())
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg.lr)
        self.loss: Optional[float] = None

    def _build(self) -> ConvValueNetwork:
        channels, height, width = self.state_shape
        return ConvValueNetwork(
            channels, height, width, self.cfg.hidden,
            hidden_layers=self.cfg.hidden_layers,
            conv_channels=self.cfg.conv_channels,
            conv_strides=self.cfg.conv_strides,
        )

    def sync_target(self) -> None:
        self.target.load_state_dict(self.net.state_dict())
        self.target.eval()

    # ------------------------------------------------------------- инференс
    @torch.no_grad()
    def value_batch(self, states: np.ndarray) -> np.ndarray:
        """Ценности для пачки afterstate-тензоров (N, 5, 20, 10)."""
        x = torch.from_numpy(np.asarray(states)).float().to(self.device)
        return self.net(x)[:, 0].cpu().numpy()

    def value(self, state: np.ndarray) -> float:
        return float(self.value_batch(np.asarray(state)[None])[0])

    def evaluate_ranked(
        self, game: TetrisGame, ranked: Sequence[PlacementEval]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Оценить переданные укладки. Возвращает (values, q_all на 40)."""
        states = []
        kept: list[PlacementEval] = []
        for item in ranked:
            placement = game.placement(item.action)
            if placement is None:
                continue
            board, lines = apply_placement(game.board, placement, game.current)
            states.append(encode_afterstate(board, lines))
            kept.append(item)
        if not states:
            return np.zeros(0, np.float32), np.full(N_ACTIONS, -np.inf, np.float32)

        values = self.value_batch(np.stack(states))
        q_all = np.full(N_ACTIONS, -np.inf, dtype=np.float32)
        for item, value in zip(kept, values):
            q_all[item.action] = float(value)
        return values, q_all

    def snapshot(
        self,
        game: TetrisGame,
        action: int,
        q_all: np.ndarray,
        action_mask: np.ndarray,
    ) -> NetworkSnapshot:
        """Снимок сети для выбранной укладки: активации и карты свёрток."""
        placement = game.placement(action)
        if placement is None:
            raise ValueError(f"Невалидная укладка: {action}")
        board, lines = apply_placement(game.board, placement, game.current)
        state = encode_afterstate(board, lines)

        x = torch.from_numpy(state[None]).float().to(self.device)
        q, conv_acts, fc_acts = self.net.forward_with_activations(x)
        return NetworkSnapshot(
            chosen_action=action,
            output_values=q_all,
            input_values=state[0].copy(),
            action_mask=np.asarray(action_mask, dtype=bool),
            valid_mask=np.asarray(game.valid_mask(), dtype=bool),
            hidden_activations=[a[0].detach().cpu().numpy() for a in fc_acts],
            feature_values=conv_acts[-1].flatten(1)[0].detach().cpu().numpy(),
            dense_weights=[fc.weight.detach().cpu().numpy() for fc in self.net.fcs],
            conv_activations=[a[0].detach().cpu().numpy() for a in conv_acts],
            ghost_cells=placement.cells,
            chosen_value=float(q[0, 0].detach().cpu()),
        )

    # ------------------------------------------------------ сохранение/загрузка
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict": self.net.state_dict(),
                "cfg": asdict(self.cfg),
                "state_shape": self.state_shape,
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str = "auto") -> "AfterstateAgent":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        fields = set(AgentConfig.__dataclass_fields__)
        cfg = AgentConfig(**{k: v for k, v in ckpt.get("cfg", {}).items() if k in fields})
        cfg.device = device
        agent = cls(cfg)
        agent.net.load_state_dict(ckpt["state_dict"])
        agent.target.load_state_dict(ckpt["state_dict"])
        agent.target.eval()
        return agent


# Совместимость с экспериментальными скриптами.
ConvQNetwork = ConvValueNetwork
