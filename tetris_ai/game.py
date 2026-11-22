"""Игровая логика тетриса без графики.

Один и тот же движок используется обучением, агентом и отрисовкой.
Никакого pygame внутри: партия из сотен фигур считается за доли секунды.

Агент принимает одно решение на фигуру: поворот (0–3) и колонку (0–9).
Фигура сразу падает в выбранную позицию и фиксируется — это стандартная
постановка для тетрис-DQN: 40 действий-«укладок», а не 40 нажатий клавиш.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterable, Optional, Sequence

COLS, ROWS = 10, 20

# Формы фигур: единица — заполненная клетка.
SHAPES: dict[str, tuple[tuple[int, ...], ...]] = {
    "I": ((0, 0, 0, 0), (1, 1, 1, 1), (0, 0, 0, 0), (0, 0, 0, 0)),
    "O": ((1, 1), (1, 1)),
    "T": ((0, 1, 0), (1, 1, 1), (0, 0, 0)),
    "S": ((0, 1, 1), (1, 1, 0), (0, 0, 0)),
    "Z": ((1, 1, 0), (0, 1, 1), (0, 0, 0)),
    "J": ((1, 0, 0), (1, 1, 1), (0, 0, 0)),
    "L": ((0, 0, 1), (1, 1, 1), (0, 0, 0)),
}

KINDS = tuple(SHAPES)
KIND_INDEX = {kind: i for i, kind in enumerate(KINDS)}

# Та же холодная палитра, что и в оригинальной игре.
COLORS = {
    "I": (86, 204, 232),
    "O": (248, 208, 92),
    "T": (178, 132, 235),
    "S": (126, 211, 145),
    "Z": (240, 112, 138),
    "J": (104, 146, 235),
    "L": (246, 160, 96),
}

# Очки за линии — как в game_tetris.py.
POINTS = (0, 100, 300, 500, 800)

# 4 поворота × 10 колонок = 40 действий.
ROTATIONS = 4
ACTIONS_PER_ROTATION = COLS
N_ACTIONS = ROTATIONS * ACTIONS_PER_ROTATION
ACTIONS = tuple(range(N_ACTIONS))

Point = tuple[int, int]


def rotate_cw(matrix: Sequence[Sequence[int]]) -> tuple[tuple[int, ...], ...]:
    """Поворот квадратной матрицы на 90° по часовой стрелке."""
    size = len(matrix)
    return tuple(
        tuple(matrix[size - 1 - y][x] for y in range(size))
        for x in range(size)
    )


_ROTATION_CACHE: dict[str, tuple[tuple[tuple[int, ...], ...], ...]] = {}


def rotations(kind: str) -> tuple[tuple[tuple[int, ...], ...], ...]:
    """Четыре поворота фигуры (включая повторы — их отсеивает valid_actions)."""
    cached = _ROTATION_CACHE.get(kind)
    if cached is None:
        mats = [SHAPES[kind]]
        for _ in range(ROTATIONS - 1):
            mats.append(rotate_cw(mats[-1]))
        cached = tuple(mats)
        _ROTATION_CACHE[kind] = cached
    return cached


def matrix_for(kind: str, rotation: int) -> tuple[tuple[int, ...], ...]:
    return rotations(kind)[rotation % ROTATIONS]


def _matrix_cells(matrix: Sequence[Sequence[int]]) -> tuple[Point, ...]:
    return tuple(
        (x, y)
        for y, row in enumerate(matrix)
        for x, value in enumerate(row)
        if value
    )


def preview_cells(kind: str) -> tuple[Point, ...]:
    """Клетки фигуры, обрезанные до её прямоугольника — для «Следующая»."""
    cells = _matrix_cells(SHAPES[kind])
    min_x = min(x for x, _ in cells)
    min_y = min(y for _, y in cells)
    return tuple((x - min_x, y - min_y) for x, y in cells)


@dataclass
class GameConfig:
    """Настройки партии и системы награждений."""

    max_pieces: int = 0          # 0 — без ограничения
    survival_bonus: float = 0.1
    line_rewards: tuple[float, float, float, float, float] = (0.0, 10.0, 25.0, 45.0, 80.0)
    height_penalty: float = 0.02
    holes_penalty: float = 0.10
    bumpiness_penalty: float = 0.02
    death_penalty: float = -40.0


@dataclass(frozen=True)
class GameView:
    """Снимок состояния, который получают кодировщики."""

    board: tuple[tuple[Optional[str], ...], ...]
    current: str
    next: str
    score: int
    lines: int
    level: int
    pieces: int
    done: bool


@dataclass(frozen=True)
class Placement:
    """Готовая укладка фигуры: поворот, колонка и клетки на доске."""

    action: int
    rotation: int
    column: int
    matrix: tuple[tuple[int, ...], ...]
    x: int
    y: int
    cells: tuple[Point, ...]


@dataclass(frozen=True)
class StepResult:
    view: GameView
    reward: float
    done: bool
    lines_cleared: int
    score: int
    pieces: int
    topped_out: bool


@dataclass(frozen=True)
class BoardMetrics:
    heights: tuple[int, ...]
    aggregate_height: int
    holes: int
    bumpiness: int
    max_height: int


class TetrisGame:
    """Тетрис с действиями-укладками (40 вариантов на фигуру)."""

    def __init__(self, config: Optional[GameConfig] = None,
                 rng: Optional[random.Random] = None):
        self.cfg = config or GameConfig()
        self.rng = rng or random.Random()
        self.reset()

    # ------------------------------------------------------------------ setup
    def reset(self) -> GameView:
        self.board: list[list[Optional[str]]] = [
            [None] * COLS for _ in range(ROWS)
        ]
        self.queue: list[str] = []
        self._refill()
        self.current = self.queue.pop(0)
        self._refill()
        self.next = self.queue[0]
        self.score = 0
        self.lines = 0
        self.level = 1
        self.pieces = 0
        self.done = False
        self._spawn()
        return self.view

    def _refill(self) -> None:
        while len(self.queue) < 7:
            bag = list(KINDS)
            self.rng.shuffle(bag)
            self.queue.extend(bag)

    def _spawn(self) -> None:
        """Поставить текущую фигуру в точку появления и проверить top-out."""
        matrix = matrix_for(self.current, 0)
        x = self.spawn_x(matrix)
        if not self.fits(matrix, x, 0):
            self.done = True

    def spawn_x(self, matrix: Sequence[Sequence[int]]) -> int:
        return (COLS - len(matrix)) // 2

    @property
    def view(self) -> GameView:
        return GameView(
            board=tuple(tuple(row) for row in self.board),
            current=self.current,
            next=self.next,
            score=self.score,
            lines=self.lines,
            level=self.level,
            pieces=self.pieces,
            done=self.done,
        )

    # ------------------------------------------------------------------- ходы
    def fits(self, matrix: Sequence[Sequence[int]], px: int, py: int) -> bool:
        for y, row in enumerate(matrix):
            for x, value in enumerate(row):
                if not value:
                    continue
                bx, by = px + x, py + y
                if bx < 0 or bx >= COLS or by < 0 or by >= ROWS:
                    return False
                if self.board[by][bx] is not None:
                    return False
        return True

    def drop_y(self, matrix: Sequence[Sequence[int]], px: int,
               start_y: int = 0) -> Optional[int]:
        """Нижняя допустимая строка для фигуры или None, если она не влезает."""
        if not self.fits(matrix, px, start_y):
            return None
        y = start_y
        while self.fits(matrix, px, y + 1):
            y += 1
        return y

    def placement(self, action: int) -> Optional[Placement]:
        """Проверить действие и вернуть готовую укладку (без изменения доски)."""
        if not 0 <= action < N_ACTIONS:
            return None
        rotation = action // ACTIONS_PER_ROTATION
        column = action % ACTIONS_PER_ROTATION
        kind = self.current
        mats = rotations(kind)
        matrix = mats[rotation]
        # Повторы поворотов (например, O и I) не нужны: одно действие на
        # уникальную ориентацию.
        if any(matrix == mats[r] for r in range(rotation)):
            return None
        y = self.drop_y(matrix, column)
        if y is None:
            return None
        cells = tuple((column + cx, y + cy) for cx, cy in _matrix_cells(matrix))
        if not cells:
            return None
        return Placement(action, rotation, column, matrix, column, y, cells)

    def valid_actions(self) -> list[int]:
        return [action for action in ACTIONS if self.placement(action) is not None]

    def valid_mask(self) -> list[bool]:
        mask = [False] * N_ACTIONS
        for action in self.valid_actions():
            mask[action] = True
        return mask

    def ghost_y(self, action: int) -> Optional[int]:
        placement = self.placement(action)
        return None if placement is None else placement.y

    def step(self, action: int) -> StepResult:
        """Уложить фигуру, убрать линии, выдать награду и заспавнить следующую."""
        if self.done:
            raise RuntimeError("Игра завершена — нужен reset()")
        placement = self.placement(action)
        if placement is None:
            self.done = True
            return StepResult(
                self.view, self.cfg.death_penalty, True, 0,
                self.score, self.pieces, True,
            )
        return self.commit(placement)

    def commit(self, placement: Placement) -> StepResult:
        """Зафиксировать уже проверенную укладку."""
        if self.done:
            raise RuntimeError("Игра завершена — нужен reset()")
        for x, y in placement.cells:
            self.board[y][x] = self.current

        full_rows = [y for y in range(ROWS) if all(self.board[y])]
        lines_cleared = len(full_rows)
        if full_rows:
            remaining = [row for y, row in enumerate(self.board)
                         if y not in set(full_rows)]
            while len(remaining) < ROWS:
                remaining.insert(0, [None] * COLS)
            self.board = remaining

        self.score += POINTS[lines_cleared] * self.level
        self.lines += lines_cleared
        self.level = 1 + self.lines // 10
        self.pieces += 1

        # Следующая фигура из очереди.
        self.current = self.next
        self._refill()
        self.next = self.queue.pop(0)
        self._spawn()

        metrics = self.metrics()
        reward = self.cfg.survival_bonus
        reward += self.cfg.line_rewards[lines_cleared]
        reward -= self.cfg.height_penalty * metrics.aggregate_height
        reward -= self.cfg.holes_penalty * metrics.holes
        reward -= self.cfg.bumpiness_penalty * metrics.bumpiness

        # Top-out — это смерть и штраф. Достижение лимита фигур — просто
        # конец тренировочной партии, без штрафа (как max_steps в «Змейке»).
        topped_out = self.done
        limit_reached = bool(self.cfg.max_pieces) and self.pieces >= self.cfg.max_pieces
        if topped_out:
            reward += self.cfg.death_penalty
        elif limit_reached:
            self.done = True

        return StepResult(
            view=self.view,
            reward=reward,
            done=self.done,
            lines_cleared=lines_cleared,
            score=self.score,
            pieces=self.pieces,
            topped_out=topped_out,
        )

    # ------------------------------------------------------------- эвристики
    def column_heights(self) -> tuple[int, ...]:
        heights = [0] * COLS
        for x in range(COLS):
            for y in range(ROWS):
                if self.board[y][x] is not None:
                    heights[x] = ROWS - y
                    break
        return tuple(heights)

    def holes_mask(self) -> list[list[bool]]:
        mask = [[False] * COLS for _ in range(ROWS)]
        for x in range(COLS):
            covered = False
            for y in range(ROWS):
                if self.board[y][x] is not None:
                    covered = True
                elif covered:
                    mask[y][x] = True
        return mask

    def depth_map(self) -> list[list[float]]:
        """Глубина «закопаности»: сколько заполненных клеток выше пустой."""
        depth = [[0.0] * COLS for _ in range(ROWS)]
        for x in range(COLS):
            filled_above = 0
            for y in range(ROWS):
                if self.board[y][x] is not None:
                    filled_above += 1
                else:
                    depth[y][x] = filled_above / ROWS
        return depth

    def row_fullness(self) -> list[float]:
        return [sum(cell is not None for cell in row) / COLS for row in self.board]

    def metrics(self) -> BoardMetrics:
        heights = self.column_heights()
        holes = sum(sum(row) for row in self.holes_mask())
        bumpiness = sum(abs(heights[i] - heights[i + 1]) for i in range(COLS - 1))
        return BoardMetrics(
            heights=heights,
            aggregate_height=sum(heights),
            holes=holes,
            bumpiness=bumpiness,
            max_height=max(heights) if heights else 0,
        )

    def current_rotation_cells(self, rotation: int) -> tuple[Point, ...]:
        """Клетки текущей фигуры в повороте rotation в точке появления."""
        matrix = matrix_for(self.current, rotation)
        x = self.spawn_x(matrix)
        return tuple((x + cx, cy) for cx, cy in _matrix_cells(matrix))

    def next_preview_cells(self) -> tuple[Point, ...]:
        """Клетки следующей фигуры в правом верхнем углу карты 10×20."""
        cells = preview_cells(self.next)
        width = max(x for x, _ in cells) + 1
        offset = COLS - width
        return tuple((offset + x, y) for x, y in cells)

    def piece_cells(self, matrix: Sequence[Sequence[int]], x: int,
                    y: int) -> tuple[Point, ...]:
        return tuple((x + cx, y + cy) for cx, cy in _matrix_cells(matrix))


def play_random_pieces(game: TetrisGame, count: int) -> Iterable[int]:
    """Небольшой помощник для тестов: случайные допустимые укладки."""
    for _ in range(count):
        if game.done:
            return
        actions = game.valid_actions()
        if not actions:
            return
        yield game.rng.choice(actions)
