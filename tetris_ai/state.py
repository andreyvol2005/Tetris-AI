"""Кодировщик доски после укладки фигуры (afterstate).

Сеть оценивает не «сырое» состояние с текущей фигурой, а результат хода:
доску после падения фигуры и удаления собранных линий. Такая функция
ценности учится гораздо быстрее: сети не нужно внутри свёрток мысленно
перебирать 40 вариантов поворота и колонки — она просто оценивает
получившуюся позицию, а агент выбирает укладку с лучшей оценкой.

Пять каналов входа:

0. занятые клетки доски;
1. высоты колонок, нормированные на 20;
2. «дыры» — пустые клетки под блоками;
3. заполненность рядов (сколько клеток из 10);
4. сколько линий собрала эта укладка (константная плоскость).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .game import COLS, ROWS

AFTERSTATE_CHANNELS = 5
AFTERSTATE_SHAPE = (AFTERSTATE_CHANNELS, ROWS, COLS)


def encode_afterstate(
    board: Sequence[Sequence[Optional[str]]],
    lines_cleared: int = 0,
) -> np.ndarray:
    """Превратить доску после укладки в тензор 5×20×10."""
    state = np.zeros(AFTERSTATE_SHAPE, dtype=np.float32)

    heights = [0] * COLS
    for x in range(COLS):
        for y in range(ROWS):
            if board[y][x] is not None:
                heights[x] = ROWS - y
                break

    for x in range(COLS):
        state[1, :, x] = heights[x] / ROWS

    for x in range(COLS):
        covered = False
        for y in range(ROWS):
            if board[y][x] is not None:
                covered = True
                state[0, y, x] = 1.0
            elif covered:
                state[2, y, x] = 1.0

    for y in range(ROWS):
        fullness = sum(board[y][x] is not None for x in range(COLS)) / COLS
        state[3, y, :] = fullness

    state[4, :, :] = min(4, max(0, int(lines_cleared))) / 4.0
    return state


def state_shape(kind: str = "afterstate") -> tuple[int, ...]:
    if kind != "afterstate":
        raise ValueError(f"Неизвестный тип состояния: {kind}")
    return AFTERSTATE_SHAPE


def state_size(kind: str = "afterstate") -> int:
    size = 1
    for dim in state_shape(kind):
        size *= dim
    return size
