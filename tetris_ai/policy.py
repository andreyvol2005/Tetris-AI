"""Выбор хода: сеть оценивает все укладки, щит может сузить выбор.

Основной режим — чистая сеть: для каждой допустимой укладки строится
afterstate, сеть предсказывает ценность, выбирается максимум. Эвристический
щит (El-Tetris) можно включить флагом ``--shield``: тогда сеть выбирает
только из нескольких лучших по эвристике укладок. Обученной сети щит не
нужен, но он полезен для недообученных моделей и для сравнения.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .expert import allowed_actions, rank_actions
from .game import N_ACTIONS

if TYPE_CHECKING:
    from .agent import AfterstateAgent
    from .game import TetrisGame


def choose_action(
    agent: "AfterstateAgent",
    game: "TetrisGame",
    shield: bool = False,
    top_k: int = 3,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Вернуть (действие, ценности всех 40 укладок, маску разрешённых)."""
    ranked = rank_actions(game)
    if not ranked:
        mask = np.zeros(N_ACTIONS, dtype=bool)
        return 0, np.full(N_ACTIONS, -np.inf, dtype=np.float32), mask

    valid_mask = np.zeros(N_ACTIONS, dtype=bool)
    valid_mask[[item.action for item in ranked]] = True

    if shield:
        allowed = set(allowed_actions(game, top_k=top_k)[0])
        candidates = [item for item in ranked if item.action in allowed]
        action_mask = np.zeros(N_ACTIONS, dtype=bool)
        action_mask[list(allowed)] = True
    else:
        candidates = ranked
        action_mask = valid_mask.copy()

    values, q_all = agent.evaluate_ranked(game, candidates)
    if values.size == 0:
        return candidates[0].action, q_all, action_mask
    best = candidates[int(np.argmax(values))]
    return best.action, q_all, action_mask
