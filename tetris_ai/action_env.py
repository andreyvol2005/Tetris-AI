"""Пошаговая среда Tetris для агента с пятью дискретными действиями."""
from __future__ import annotations
import random
from dataclasses import dataclass
from typing import Optional
import numpy as np
from .game import COLS, ROWS, KINDS, SHAPES, COLORS, GameConfig, GameView, POINTS, matrix_for, rotate_cw

ACTIONS = ("left", "right", "rotate_cw", "rotate_ccw", "soft_drop")
N_ACTIONS = len(ACTIONS)

def _cells(matrix):
    return [(x, y) for y, row in enumerate(matrix) for x, v in enumerate(row) if v]

class ActionTetrisGame:
    """Один вызов step — одно решение сети; гравитация действует автоматически."""
    def __init__(self, config: Optional[GameConfig] = None, rng=None, gravity_period: int = 6):
        self.cfg = config or GameConfig()
        self.rng = rng or random.Random()
        self.gravity_period = max(1, int(gravity_period))
        self.reset()

    def _refill(self):
        while len(self.queue) < 7:
            bag = list(KINDS)
            self.rng.shuffle(bag)
            self.queue.extend(bag)

    def reset(self):
        self.board = [[None] * COLS for _ in range(ROWS)]
        self.queue = []
        self._refill()
        self.current = self.queue.pop(0)
        self.next = self.queue.pop(0)
        self._refill()
        self.score = self.lines = self.pieces = 0
        self.level = 1
        self.done = False
        self.x = self.spawn_x(matrix_for(self.current, 0))
        self.y = 0
        self.rotation = 0
        self.gravity_counter = 0
        self._spawn_failed = not self.fits(self.current_matrix, self.x, self.y)
        self.done = self._spawn_failed
        return self.view

    @property
    def current_matrix(self):
        return matrix_for(self.current, self.rotation)

    @property
    def view(self):
        return GameView(tuple(tuple(r) for r in self.board), self.current, self.next,
                        self.score, self.lines, self.level, self.pieces, self.done)

    def spawn_x(self, matrix):
        return (COLS - len(matrix)) // 2

    def fits(self, matrix, px, py):
        for cx, cy in _cells(matrix):
            bx, by = px + cx, py + cy
            if bx < 0 or bx >= COLS or by < 0 or by >= ROWS:
                return False
            if self.board[by][bx] is not None:
                return False
        return True

    def _rotation_position(self, direction):
        new_rotation = (self.rotation + direction) % 4
        matrix = matrix_for(self.current, new_rotation)
        for dx in (0, -1, 1, -2, 2):
            if self.fits(matrix, self.x + dx, self.y):
                return new_rotation, self.x + dx
        return None

    def action_mask(self):
        cw = self._rotation_position(1)
        ccw = self._rotation_position(-1)
        return np.asarray([
            self.fits(self.current_matrix, self.x - 1, self.y),
            self.fits(self.current_matrix, self.x + 1, self.y),
            cw is not None,
            ccw is not None,
            True,
        ], dtype=bool)

    def ghost_y(self):
        y = self.y
        while self.fits(self.current_matrix, self.x, y + 1):
            y += 1
        return y

    def encode(self):
        """Пять каналов: занятые клетки, активная фигура, тень, высоты, дыры."""
        state = np.zeros((5, ROWS, COLS), dtype=np.float32)
        heights = [0] * COLS
        for x in range(COLS):
            for y in range(ROWS):
                if self.board[y][x] is not None:
                    state[0, y, x] = 1.0
                    heights[x] = ROWS - y
        for cx, cy in _cells(self.current_matrix):
            bx, by = self.x + cx, self.y + cy
            if 0 <= bx < COLS and 0 <= by < ROWS:
                state[1, by, bx] = 1.0
        gy = self.ghost_y()
        for cx, cy in _cells(self.current_matrix):
            bx, by = self.x + cx, gy + cy
            if 0 <= bx < COLS and 0 <= by < ROWS and not state[0, by, bx]:
                state[2, by, bx] = 1.0
        for x, h in enumerate(heights):
            state[3, :, x] = h / ROWS
        for x in range(COLS):
            covered = False
            for y in range(ROWS):
                if self.board[y][x] is not None:
                    covered = True
                elif covered:
                    state[4, y, x] = 1.0
        return state

    def _lock_piece(self):
        for cx, cy in _cells(self.current_matrix):
            bx, by = self.x + cx, self.y + cy
            if 0 <= by < ROWS and 0 <= bx < COLS:
                self.board[by][bx] = self.current
        full = [i for i, row in enumerate(self.board) if all(row)]
        cleared = len(full)
        if full:
            full_set = set(full)
            self.board = [row for i, row in enumerate(self.board) if i not in full_set]
            while len(self.board) < ROWS:
                self.board.insert(0, [None] * COLS)
        self.score += POINTS[cleared] * self.level
        self.lines += cleared
        self.level = 1 + self.lines // 10
        self.pieces += 1
        self.current = self.next
        self.next = self.queue.pop(0)
        self._refill()
        self.rotation = 0
        self.x = self.spawn_x(self.current_matrix)
        self.y = 0
        self.gravity_counter = 0
        self.done = not self.fits(self.current_matrix, self.x, self.y)
        metrics = self._metrics()
        reward = self.cfg.survival_bonus + self.cfg.line_rewards[cleared]
        reward -= self.cfg.height_penalty * metrics[0]
        reward -= self.cfg.holes_penalty * metrics[1]
        reward -= self.cfg.bumpiness_penalty * metrics[2]
        if self.done:
            reward += self.cfg.death_penalty
        if self.cfg.max_pieces and self.pieces >= self.cfg.max_pieces:
            self.done = True
        return reward, cleared

    def _metrics(self):
        heights = [0] * COLS
        for x in range(COLS):
            for y in range(ROWS):
                if self.board[y][x] is not None:
                    heights[x] = ROWS - y
                    break
        holes = 0
        for x in range(COLS):
            seen = False
            for y in range(ROWS):
                if self.board[y][x] is not None:
                    seen = True
                elif seen:
                    holes += 1
        bump = sum(abs(heights[i] - heights[i + 1]) for i in range(COLS - 1))
        return sum(heights), holes, bump

    def step(self, action: int):
        if self.done:
            raise RuntimeError("Игра завершена")
        action = int(action)
        if not 0 <= action < N_ACTIONS:
            raise ValueError("Действие должно быть от 0 до 4")
        reward, cleared = -0.001, 0
        if action == 0 and self.fits(self.current_matrix, self.x - 1, self.y):
            self.x -= 1
        elif action == 1 and self.fits(self.current_matrix, self.x + 1, self.y):
            self.x += 1
        elif action in (2, 3):
            result = self._rotation_position(1 if action == 2 else -1)
            if result is not None:
                self.rotation, self.x = result
        elif action == 4:
            if self.fits(self.current_matrix, self.x, self.y + 1):
                self.y += 1
            else:
                extra, cleared = self._lock_piece()
                reward += extra
                return self.view, reward, self.done, {"lines_cleared": cleared, "locked": True}
        self.gravity_counter += 1
        if self.gravity_counter >= self.gravity_period:
            self.gravity_counter = 0
            if self.fits(self.current_matrix, self.x, self.y + 1):
                self.y += 1
            else:
                extra, cleared = self._lock_piece()
                reward += extra
                return self.view, reward, self.done, {"lines_cleared": cleared, "locked": True}
        return self.view, reward, self.done, {"lines_cleared": 0, "locked": False}
