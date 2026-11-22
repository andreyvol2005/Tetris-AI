"""Эвристический учитель и «щит» для тетриса.

Для каждой допустимой укладки считается классическая оценка:

* собранные линии — плюс;
* суммарная высота стопки — минус;
* дыры под блоками — минус;
* «бугристость» поверхности — минус.

Веса взяты из известной эвристики El-Tetris. Учитель играет заметно
сильнее случайного агента и даёт демонстрации для DQfD. При игре тот же
рейтинг используется как мягкий щит: сеть выбирает ход только из нескольких
лучших по эвристике укладок. Это аналог BFS-щита в «Змейке».
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

from .game import COLS, ROWS, Placement, TetrisGame

# Классические веса El-Tetris.
LINE_WEIGHT = 0.760666
HEIGHT_WEIGHT = 0.510066
HOLE_WEIGHT = 0.35663
BUMPINESS_WEIGHT = 0.184483


@dataclass(frozen=True)
class PlacementEval:
    action: int
    lines_cleared: int
    aggregate_height: int
    holes: int
    bumpiness: int
    max_height: int
    score: float


@dataclass(frozen=True)
class BoardStats:
    heights: tuple[int, ...]
    aggregate_height: int
    holes: int
    bumpiness: int
    max_height: int


def _stats(board: Sequence[Sequence[Optional[str]]]) -> BoardStats:
    heights = [0] * COLS
    for x in range(COLS):
        for y in range(ROWS):
            if board[y][x] is not None:
                heights[x] = ROWS - y
                break

    holes = 0
    for x in range(COLS):
        covered = False
        for y in range(ROWS):
            if board[y][x] is not None:
                covered = True
            elif covered:
                holes += 1

    bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(COLS - 1))
    return BoardStats(
        heights=tuple(heights),
        aggregate_height=sum(heights),
        holes=holes,
        bumpiness=bumpiness,
        max_height=max(heights),
    )


def apply_placement(
    board: Sequence[Sequence[Optional[str]]],
    placement: Placement,
    kind: str,
) -> tuple[list[list[Optional[str]]], int]:
    """Скопировать доску, поставить фигуру и убрать полные линии."""
    result = [list(row) for row in board]
    for x, y in placement.cells:
        result[y][x] = kind
    full_rows = [y for y in range(ROWS) if all(result[y])]
    if full_rows:
        drop = set(full_rows)
        result = [row for y, row in enumerate(result) if y not in drop]
        while len(result) < ROWS:
            result.insert(0, [None] * COLS)
    return result, len(full_rows)


def evaluate_action(game: TetrisGame, action: int) -> Optional[PlacementEval]:
    placement = game.placement(action)
    if placement is None:
        return None
    board, lines = apply_placement(game.board, placement, game.current)
    stats = _stats(board)
    score = (
        LINE_WEIGHT * lines
        - HEIGHT_WEIGHT * stats.aggregate_height
        - HOLE_WEIGHT * stats.holes
        - BUMPINESS_WEIGHT * stats.bumpiness
    )
    return PlacementEval(
        action=action,
        lines_cleared=lines,
        aggregate_height=stats.aggregate_height,
        holes=stats.holes,
        bumpiness=stats.bumpiness,
        max_height=stats.max_height,
        score=score,
    )


def rank_actions(game: TetrisGame) -> list[PlacementEval]:
    """Все допустимые укладки, лучшие по эвристике — первыми."""
    ranked = [ev for action in game.valid_actions()
              if (ev := evaluate_action(game, action)) is not None]
    ranked.sort(key=lambda item: (-item.score, item.action))
    return ranked


def expert_action(game: TetrisGame) -> int:
    """Лучший ход по эвристике (учитель для DQfD)."""
    ranked = rank_actions(game)
    if not ranked:
        return 0
    return ranked[0].action


def allowed_actions(game: TetrisGame, top_k: int = 3) -> tuple[list[int], list[PlacementEval]]:
    """Мягкий щит: несколько лучших по эвристике укладок."""
    ranked = rank_actions(game)
    if not ranked:
        return [], ranked
    top_k = max(1, int(top_k))
    return [item.action for item in ranked[:top_k]], ranked
