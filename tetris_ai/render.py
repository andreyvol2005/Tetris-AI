"""Отрисовка тетриса и панели нейросети.

Слева — игровое поле 10×20 в стиле оригинального game_tetris.py, справа —
чёрная панель пошаговой DQN-сети: нейроны скрытых слоёв, пять выходов-действий и их текущие Q-оценки.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pygame
import pygame.freetype

from .action_agent import NetworkSnapshot
from .game import COLS, COLORS, ROWS, TetrisGame, preview_cells

ASSETS = Path(__file__).resolve().parent.parent / "assets"

CELL = 45
BOARD_X, BOARD_Y = 30, 60
BOARD_W, BOARD_H = COLS * CELL, ROWS * CELL
RIGHT_X = BOARD_X + BOARD_W + 30
PANEL_W = 240
GAME_W = RIGHT_X + PANEL_W + 30
NET_W = 450
WINDOW = (GAME_W + NET_W, 1000)

PREVIEW_RECT = pygame.Rect(RIGHT_X, 60, PANEL_W, 190)

# Цвета панели.
BG_NET = (12, 12, 18)
NEURON_BG = (40, 40, 55)
NEURON_BORDER = (180, 180, 200)
ACT_COLOR = (0, 255, 120)
WEIGHT_POS = (80, 140, 255)
WEIGHT_NEG = (255, 80, 80)
CHOSEN_COLOR = (255, 220, 60)
TEXT_COLOR = (220, 220, 230)


@dataclass
class PieceVisual:
    """Фигура для отрисовки: матрица, позиция и вид."""

    kind: str
    matrix: Sequence[Sequence[int]]
    x: float
    y: float

    def cells(self) -> List[Tuple[int, int]]:
        return [
            (int(round(self.x)) + x, int(round(self.y)) + y)
            for y, row in enumerate(self.matrix)
            for x, value in enumerate(row)
            if value
        ]


def shade(color: Tuple[int, int, int], factor: float) -> Tuple[int, int, int]:
    return tuple(max(0, min(255, int(channel * factor))) for channel in color)


def draw_block(surface: pygame.Surface, px: int, py: int,
               color: Tuple[int, int, int], size: int = CELL) -> None:
    rect = pygame.Rect(px, py, size, size)
    pygame.draw.rect(surface, shade(color, 0.5), rect)
    pygame.draw.rect(surface, color, rect.inflate(-4, -4))


def draw_ghost(surface: pygame.Surface, px: int, py: int,
               color: Tuple[int, int, int]) -> None:
    rect = pygame.Rect(px + 3, py + 3, CELL - 6, CELL - 6)
    pygame.draw.rect(surface, (24, 20, 48), rect)
    pygame.draw.rect(surface, shade(color, 0.7), rect, 2)


def draw_panel(surface: pygame.Surface, rect: pygame.Rect, radius: int = 10) -> None:
    panel = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(panel, (24, 20, 48, 200), panel.get_rect(), border_radius=radius)
    surface.blit(panel, rect.topleft)
    pygame.draw.rect(surface, (96, 86, 160), rect, 2, border_radius=radius)


class Renderer:
    def __init__(self, headless: bool = False, show_network: bool = True,
                 shield: bool = False):
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        pygame.init()
        pygame.freetype.init()
        self.headless = headless
        self.show_network = show_network
        self.shield = shield
        self.size = WINDOW if show_network else (GAME_W, 1000)
        self.screen = pygame.display.set_mode(self.size)
        pygame.display.set_caption("Тетрис с ИИ")
        pygame.display.set_icon(self._make_icon())

        self.ft_font = pygame.freetype.Font(str(ASSETS / "font.otf"), 40)
        self.bg = self._make_background()

    # ------------------------------------------------------------ оформление
    def _make_icon(self) -> pygame.Surface:
        icon = pygame.Surface((32, 32), pygame.SRCALPHA)
        for x, y in ((1, 0), (0, 1), (1, 1), (2, 1)):
            draw_block(icon, 1 + x * 10, 6 + y * 10, COLORS["T"], 10)
        return icon

    def _make_background(self) -> pygame.Surface:
        width, height = self.size
        bg = pygame.Surface((width, height))
        top, bottom = (16, 14, 36), (38, 30, 74)
        for y in range(height):
            t = y / (height - 1)
            color = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
            pygame.draw.line(bg, color, (0, y), (width, y))

        glow = pygame.Surface((width, height), pygame.SRCALPHA)
        cx, cy = BOARD_X + BOARD_W // 2, BOARD_Y + BOARD_H // 2
        for radius in range(520, 30, -12):
            alpha = int(2 + 24 * (1 - radius / 520))
            pygame.draw.circle(glow, (98, 78, 215, alpha), (cx, cy), radius)
        bg.blit(glow, (0, 0))

        for x in range(20, width, 40):
            for y in range(20, height, 40):
                pygame.draw.circle(bg, (48, 42, 90), (x, y), 1)
        return bg

    def text(self, value: str, color, size: int) -> pygame.Surface:
        surf, _ = self.ft_font.render(value, fgcolor=color, size=size)
        return surf

    def _draw_board_frame(self) -> None:
        rect = pygame.Rect(BOARD_X, BOARD_Y, BOARD_W, BOARD_H)
        pygame.draw.rect(self.screen, (13, 11, 30), rect)
        for i in range(1, COLS):
            x = BOARD_X + i * CELL
            pygame.draw.line(self.screen, (32, 28, 60),
                             (x, BOARD_Y), (x, BOARD_Y + BOARD_H))
        for j in range(1, ROWS):
            y = BOARD_Y + j * CELL
            pygame.draw.line(self.screen, (32, 28, 60),
                             (BOARD_X, y), (BOARD_X + BOARD_W, y))
        pygame.draw.rect(self.screen, (108, 94, 200), rect, 2)

    def _draw_preview(self, game: TetrisGame) -> None:
        matrix = preview_cells(game.next)
        cells = [(x, y) for y, row in enumerate(matrix)
                 for x, value in enumerate(row) if value]
        if not cells:
            return
        color = COLORS[game.next]
        size = 28
        min_x = min(c[0] for c in cells)
        max_x = max(c[0] for c in cells)
        min_y = min(c[1] for c in cells)
        max_y = max(c[1] for c in cells)
        width = (max_x - min_x + 1) * size
        height = (max_y - min_y + 1) * size
        ox = PREVIEW_RECT.centerx - width // 2 - min_x * size
        oy = PREVIEW_RECT.y + 115 - height // 2 - min_y * size
        for x, y in cells:
            draw_block(self.screen, ox + x * size, oy + y * size, color, size)

    # -------------------------------------------------------------- отрисовка
    def draw_game(self, game: TetrisGame, best: int, info: str = "",
                  piece: Optional[PieceVisual] = None,
                  ghost: Optional[PieceVisual] = None,
                  flash: float = 0.0, paused: bool = False) -> None:
        self.screen.blit(self.bg, (0, 0))
        self._draw_board_frame()

        for y in range(ROWS):
            for x in range(COLS):
                kind = game.board[y][x]
                if kind:
                    draw_block(self.screen, BOARD_X + x * CELL,
                               BOARD_Y + y * CELL, COLORS[kind])

        if ghost is not None:
            color = COLORS[ghost.kind]
            for x, y in ghost.cells():
                if 0 <= y < ROWS:
                    draw_ghost(self.screen, BOARD_X + x * CELL,
                               BOARD_Y + y * CELL, color)

        if piece is not None:
            color = COLORS[piece.kind]
            for x, y in piece.cells():
                if 0 <= y < ROWS:
                    draw_block(self.screen, BOARD_X + x * CELL,
                               BOARD_Y + y * CELL, color)

        if flash > 0:
            overlay = pygame.Surface((BOARD_W, BOARD_H), pygame.SRCALPHA)
            overlay.fill((255, 255, 255, int(120 * max(0.0, min(1.0, flash)))))
            self.screen.blit(overlay, (BOARD_X, BOARD_Y))

        self._draw_hud(game, best, info)

        if game.done:
            self._draw_game_over(game, best)
        elif paused:
            self._draw_pause()

    def _draw_hud(self, game: TetrisGame, best: int, info: str) -> None:
        draw_panel(self.screen, PREVIEW_RECT)
        label = self.text("Следующая", (222, 218, 255), 20)
        self.screen.blit(label, label.get_rect(
            center=(PREVIEW_RECT.centerx, PREVIEW_RECT.y + 24)))
        self._draw_preview(game)

        x0 = RIGHT_X
        x1 = RIGHT_X + PANEL_W
        self.screen.blit(self.text(f"Счёт: {game.score}", "white", 32), (x0, 280))
        self.screen.blit(self.text(f"Рекорд: {best}", "white", 32), (x0, 335))
        self.screen.blit(self.text(f"Линии: {game.lines}", (222, 218, 255), 20),
                         (x0, 400))
        self.screen.blit(self.text(f"Уровень: {game.level}", (222, 218, 255), 20),
                         (x0, 434))
        if info:
            self.screen.blit(self.text(info, (190, 230, 205), 18), (x0, 468))

        pygame.draw.line(self.screen, (70, 62, 120), (x0, 505), (x1, 505), 2)
        hints = (
            "Сеть + щит" if self.shield else "Чистая сеть",
            "P — пауза",
            "S — скорость",
            "Enter — заново",
        )
        for i, line in enumerate(hints):
            self.screen.blit(self.text(line, (186, 180, 230), 18),
                             (x0, 525 + i * 32))

    def _draw_game_over(self, game: TetrisGame, best: int) -> None:
        overlay = pygame.Surface((GAME_W, 1000), pygame.SRCALPHA)
        overlay.fill((10, 8, 25, 185))
        self.screen.blit(overlay, (0, 0))
        title = self.text("Игра окончена", "white", 62)
        self.screen.blit(title, title.get_rect(center=(GAME_W // 2, 410)))
        result = self.text(f"Счёт: {game.score} · линии: {game.lines}",
                           (215, 210, 250), 30)
        self.screen.blit(result, result.get_rect(center=(GAME_W // 2, 475)))
        record = self.text(f"Рекорд: {best}", (190, 230, 205), 24)
        self.screen.blit(record, record.get_rect(center=(GAME_W // 2, 520)))
        again = self.text("Клик или Enter — новая игра", (190, 185, 230), 20)
        self.screen.blit(again, again.get_rect(center=(GAME_W // 2, 575)))

    def _draw_pause(self) -> None:
        overlay = pygame.Surface((GAME_W, 1000), pygame.SRCALPHA)
        overlay.fill((10, 8, 25, 170))
        self.screen.blit(overlay, (0, 0))
        title = self.text("Пауза", "white", 62)
        self.screen.blit(title, title.get_rect(center=(GAME_W // 2, 450)))
        again = self.text("P — продолжить", (200, 195, 240), 20)
        self.screen.blit(again, again.get_rect(center=(GAME_W // 2, 515)))

    # ------------------------------------------------------- панель нейросети
    @staticmethod
    def _bright(vals: np.ndarray, floor: float = 0.06) -> np.ndarray:
        v = np.abs(np.asarray(vals, dtype=np.float32)).ravel()
        if v.size == 0:
            return v
        peak = float(v.max())
        if peak > 1e-9:
            v = v / peak
        return np.clip(floor + (1.0 - floor) * v, 0.0, 1.0)

    @staticmethod
    def _q_color(value: float, low: float, high: float) -> Tuple[int, int, int]:
        if high - low < 1e-9:
            t = 0.5
        else:
            t = max(0.0, min(1.0, (value - low) / (high - low)))
        if t < 0.5:
            k = t * 2
            return (int(35 + 20 * k), int(65 + 120 * k), int(125 + 60 * k))
        k = (t - 0.5) * 2
        return (int(55 + 25 * k), int(185 + 45 * k), int(185 - 55 * k))

    def draw_network(self, snap: NetworkSnapshot) -> None:
        """Отображает реальные слои afterstate-CNN и оценки вариантов укладки."""
        if not self.show_network:
            return

        panel_x = GAME_W + 15
        pygame.draw.rect(self.screen, BG_NET, (GAME_W, 0, NET_W, 1000))
        self.screen.blit(self.text("Afterstate CNN · прохождение сигнала", TEXT_COLOR, 14),
                         (panel_x, 8))
        self.screen.blit(self.text("Conv 16→32→32 · 3×128 · выход V(s) · 40 укладок",
                                   (130, 130, 150), 10), (panel_x, 27))

        # Нейроны: последний выход сети — одно значение V(s), а не 40 действий.
        top, bottom, shown = 90, 675, 16
        features = np.asarray(snap.feature_values, dtype=np.float32).ravel()
        feature_idx = (np.linspace(0, features.size - 1, shown).astype(int)
                       if features.size else np.zeros(0, dtype=int))
        shown_input = features[feature_idx] if features.size else np.zeros(shown, dtype=np.float32)
        hidden = [np.asarray(v, dtype=np.float32).ravel()[:shown]
                  for v in snap.hidden_activations]
        layer_values = [shown_input, *hidden, np.asarray([snap.chosen_value], dtype=np.float32)]
        layer_brights = [self._bright(v) for v in layer_values[:-1]]
        layer_brights.append(np.asarray([0.85], dtype=np.float32))

        xs = [panel_x + 25, panel_x + 90, panel_x + 155, panel_x + 220, panel_x + 315]

        def coords_for(values, x):
            if len(values) == 1:
                return [(int(x), (top + bottom) // 2)]
            step = (bottom - top) / max(1, len(values))
            return [(int(x), int(top + step / 2 + i * step))
                    for i in range(len(values))]

        coords = [coords_for(values, xs[i]) for i, values in enumerate(layer_values)]

        mats = []
        for k, weight in enumerate(snap.dense_weights):
            if k == 0:
                mats.append(weight[:shown, feature_idx])
            elif k == len(snap.dense_weights) - 1:
                mats.append(weight[:1, :shown])
            else:
                mats.append(weight[:shown, :shown])

        connections = pygame.Surface((NET_W, 1000), pygame.SRCALPHA)
        for k, weight in enumerate(mats):
            if k + 1 >= len(coords):
                break
            src_bright = layer_brights[k]
            for i, (x1, y1) in enumerate(coords[k]):
                if i >= weight.shape[1]:
                    continue
                activity = float(src_bright[i]) if i < len(src_bright) else 0.5
                for j, (x2, y2) in enumerate(coords[k + 1]):
                    if j >= weight.shape[0]:
                        continue
                    w = float(weight[j, i])
                    if abs(w) < 0.02:
                        continue
                    color = WEIGHT_POS if w > 0 else WEIGHT_NEG
                    alpha = int(20 + 185 * min(1.0, abs(w) * 2.5) *
                                (0.15 + 0.85 * activity))
                    pygame.draw.line(connections, (*color, alpha),
                                     (x1 - GAME_W, y1), (x2 - GAME_W, y2), 1)
        self.screen.blit(connections, (GAME_W, 0))

        for li, layer in enumerate(coords):
            for j, (x, y) in enumerate(layer):
                b = float(layer_brights[li][j]) if j < len(layer_brights[li]) else 0.0
                base = 35 + int(160 * b)
                radius = 9 if li == len(coords) - 1 else 5
                pygame.draw.circle(self.screen, NEURON_BG, (x, y), radius)
                pygame.draw.circle(self.screen, CHOSEN_COLOR if li == len(coords) - 1
                                   else (base, base, min(255, base + 25)),
                                   (x, y), max(2, radius - 2))
                pygame.draw.circle(self.screen, NEURON_BORDER, (x, y), radius, 1)

        layer_names = ["признаки", "скр. 1", "скр. 2", "скр. 3", "V(s)"]
        for i, name in enumerate(layer_names):
            label = self.text(name, TEXT_COLOR, 10)
            self.screen.blit(label, (xs[i] - label.get_width() // 2, 700))
        value_label = self.text(f"ценность позиции: {snap.chosen_value:+.3f}",
                                CHOSEN_COLOR, 12)
        self.screen.blit(value_label, (panel_x, 730))

        # Отдельная матрица 4×10 показывает оценки допустимых укладок.
        # Это кандидаты, оценённые одной и той же сетью; они не являются
        # отдельными нейронами выходного слоя.
        q_values = np.asarray(snap.output_values, dtype=np.float32).reshape(-1)
        mask = np.asarray(snap.action_mask, dtype=bool).reshape(-1)
        finite = q_values[np.isfinite(q_values)]
        low = float(finite.min()) if finite.size else -1.0
        high = float(finite.max()) if finite.size else 1.0
        self.screen.blit(self.text("Оценки укладок: поворот × колонка",
                                   TEXT_COLOR, 11), (panel_x, 770))
        cell_w, cell_h = 35, 29
        grid_x, grid_y = panel_x + 42, 798
        for rotation in range(4):
            row_y = grid_y + rotation * 36
            rot_label = self.text(f"{rotation * 90:3d}°", (145, 145, 165), 9)
            self.screen.blit(rot_label, (panel_x, row_y + 7))
            for column in range(10):
                action = rotation * 10 + column
                x = grid_x + column * cell_w
                rect = pygame.Rect(x, row_y, cell_w - 3, cell_h)
                evaluated = action < len(mask) and bool(mask[action])
                value = float(q_values[action]) if action < len(q_values) else float("-inf")
                fill = self._q_color(value, low, high) if evaluated and np.isfinite(value) else (48, 48, 58)
                pygame.draw.rect(self.screen, fill, rect, border_radius=3)
                border = CHOSEN_COLOR if action == snap.chosen_action else (85, 85, 100)
                pygame.draw.rect(self.screen, border, rect,
                                 2 if action == snap.chosen_action else 1, border_radius=3)
                txt = f"{value:+.1f}" if evaluated and np.isfinite(value) else "—"
                label = self.text(txt, (245, 245, 250) if evaluated else (105, 105, 118), 8)
                self.screen.blit(label, label.get_rect(center=rect.center))

        legend = self.text("Жёлтая рамка — выбранная укладка · серый — не оценивалась",
                           (125, 125, 145), 9)
        self.screen.blit(legend, (panel_x, 950))

    # --------------------------------------------------------------- общий вызов
    def draw(self, game: TetrisGame, best: int, info: str = "",
             piece: Optional[PieceVisual] = None,
             ghost: Optional[PieceVisual] = None,
             snapshot: Optional[NetworkSnapshot] = None,
             flash: float = 0.0, paused: bool = False) -> None:
        self.draw_game(game, best, info, piece, ghost, flash, paused)
        if self.show_network and snapshot is not None:
            self.draw_network(snapshot)
        pygame.display.update()

    def pump(self):
        """Забрать события. None — окно закрыли."""
        events = pygame.event.get()
        for event in events:
            if event.type == pygame.QUIT:
                return None
        return events

    def wait_click(self) -> bool:
        while True:
            events = pygame.event.get()
            for event in events:
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    return True
                if event.type == pygame.KEYDOWN and event.key in (
                    pygame.K_RETURN, pygame.K_KP_ENTER, pygame.K_SPACE,
                ):
                    return True

    def save_screenshot(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.screen, str(path))

    def close(self) -> None:
        pygame.quit()
