"""Отрисовка тетриса и панели нейросети.

Слева — игровое поле 10×20 в стиле оригинального game_tetris.py, справа —
чёрная панель afterstate-сети: карта доски после укладки, карты свёрток,
нейроны скрытых слоёв, единственный выход-ценность и сетка 4×10 с оценками
всех укладок. Выбранная укладка подсвечена, невалидные клетки зачёркнуты,
отсечённые щитом — потушены.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pygame
import pygame.freetype

from .agent import NetworkSnapshot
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

    def _draw_input_map(self, snap: NetworkSnapshot, x: int, y: int,
                        cell: int = 6) -> None:
        board = np.asarray(snap.input_values)
        if board.ndim != 2:
            return
        h, w = board.shape
        pygame.draw.rect(self.screen, (55, 55, 70),
                         (x - 2, y - 2, w * cell + 3, h * cell + 3), 1)
        for yy in range(h):
            for xx in range(w):
                color = (55, 105, 205) if board[yy, xx] > 0.5 else (18, 18, 26)
                pygame.draw.rect(self.screen, color,
                                 (x + xx * cell, y + yy * cell, cell - 1, cell - 1))

        for cx, cy in snap.ghost_cells:
            if 0 <= cx < w and 0 <= cy < h:
                pygame.draw.rect(self.screen, (70, 170, 120),
                                 (x + cx * cell, y + cy * cell, cell - 1, cell - 1),
                                 1)

    def _draw_conv_grid(self, acts: np.ndarray, x: int, y: int, cell: int,
                        label: str, cols: int = 8, count: int = 16) -> None:
        if acts is None or acts.size == 0:
            return
        lbl = self.text(label, (150, 150, 170), 10)
        self.screen.blit(lbl, (x, y - 13))
        gap = 3
        n_maps = min(count, int(acts.shape[0]))
        height, width = np.asarray(acts[0]).shape
        for k in range(n_maps):
            fmap = np.asarray(acts[k], dtype=np.float32)
            peak = float(fmap.max())
            if peak > 1e-9:
                fmap = fmap / peak
            gx = x + (k % cols) * (width * cell + gap)
            gy = y + (k // cols) * (height * cell + gap)
            for yy in range(height):
                for xx in range(width):
                    b = float(np.clip(fmap[yy, xx], 0.0, 1.0)) ** 0.65
                    color = (int(20 + 225 * b), int(25 + 225 * b), int(35 + 220 * b))
                    pygame.draw.rect(self.screen, color,
                                     (gx + xx * cell, gy + yy * cell, cell, cell))
            pygame.draw.rect(self.screen, (70, 70, 95),
                             (gx - 1, gy - 1, width * cell + 1, height * cell + 1),
                             1)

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
        if not self.show_network:
            return

        panel_x = GAME_W + 15
        pygame.draw.rect(self.screen, BG_NET, (GAME_W, 0, NET_W, 1000))
        title_text = ("Нейросеть ценности + щит" if self.shield
                      else "Нейросеть ценности")
        self.screen.blit(self.text(title_text, TEXT_COLOR, 14), (panel_x, 8))
        subtitle = "afterstate 5×20×10 · 3×128 · 40 укладок"
        self.screen.blit(self.text(subtitle, (130, 130, 150), 10),
                         (panel_x, 27))

        # ------------------------------------------------------------ вход
        self.screen.blit(self.text("вход: после укладки", (150, 150, 170), 10),
                         (panel_x, 43))
        self._draw_input_map(snap, panel_x, 56, cell=6)
        self.screen.blit(
            self.text("каналы: доска · высоты · дыры · ряды · линии",
                      (95, 95, 110), 9),
            (panel_x, 186),
        )

        conv = snap.conv_activations
        if len(conv) > 0:
            self._draw_conv_grid(
                conv[0], panel_x + 150, 56, 3,
                f"свёртка 1 · {min(16, conv[0].shape[0])}/{conv[0].shape[0]}",
                cols=8, count=16,
            )
        if len(conv) > 1:
            self._draw_conv_grid(
                conv[1], panel_x, 210, 3,
                f"свёртка 2 · {min(32, conv[1].shape[0])}/{conv[1].shape[0]}",
                cols=16, count=32,
            )
        if len(conv) > 2:
            self._draw_conv_grid(
                conv[2], panel_x, 300, 3,
                f"свёртка 3 · {min(32, conv[2].shape[0])}/{conv[2].shape[0]}",
                cols=16, count=32,
            )
        self.screen.blit(
            self.text("яркость карты = активация фильтра", (95, 95, 110), 9),
            (panel_x, 372),
        )
        pygame.draw.line(self.screen, (45, 45, 58),
                         (panel_x, 386), (panel_x + 405, 386))

        # -------------------------------------------------- скрытые слои
        top, bottom = 415, 700
        shown = 16
        feature_values = np.asarray(snap.feature_values).ravel()
        if feature_values.size:
            feature_idx = np.linspace(0, feature_values.size - 1, shown).astype(int)
            shown_input = feature_values[feature_idx]
        else:
            feature_idx = np.zeros(0, dtype=int)
            shown_input = np.zeros(shown, dtype=np.float32)
        hidden = [np.asarray(h).ravel()[:shown] for h in snap.hidden_activations]
        layer_values = [shown_input, *hidden]
        layer_brights = [self._bright(v) for v in layer_values]

        xs = [panel_x + 30, panel_x + 90, panel_x + 150, panel_x + 210]
        value_x = panel_x + 270
        value_y = int((top + bottom) / 2)

        def layer_coords(values: np.ndarray, x: int) -> List[Tuple[int, int]]:
            step = (bottom - top) / max(1, len(values))
            return [(int(x), int(top + step / 2 + i * step))
                    for i in range(len(values))]

        coords = [layer_coords(v, xs[i]) for i, v in enumerate(layer_values)]
        coords.append([(value_x, value_y)])

        # Матрицы весов для показанных нейронов.
        mats: List[np.ndarray] = []
        for k, weight in enumerate(snap.dense_weights):
            if k == 0:
                if feature_idx.size == 0:
                    continue
                mats.append(weight[:shown][:, feature_idx])
            elif k == len(snap.dense_weights) - 1:
                mats.append(weight[:, :shown])
            else:
                mats.append(weight[:shown, :shown])

        connections = pygame.Surface((NET_W, 1000), pygame.SRCALPHA)
        for k, weight in enumerate(mats):
            if k + 1 >= len(coords):
                break
            src_bright = layer_brights[k] if k < len(layer_brights) else np.ones(shown)
            for i, (x1, y1) in enumerate(coords[k]):
                if i >= weight.shape[1]:
                    continue
                act = float(src_bright[i]) if i < len(src_bright) else 0.5
                for j, (x2, y2) in enumerate(coords[k + 1]):
                    if j >= weight.shape[0]:
                        continue
                    w = float(weight[j, i])
                    if abs(w) < 0.02:
                        continue
                    color = WEIGHT_POS if w > 0 else WEIGHT_NEG
                    thickness = max(1, min(4, int(1 + 6 * abs(w))))
                    alpha = int(20 + 190 * min(1.0, abs(w) * 2.5)
                                * (0.15 + 0.85 * act))
                    pygame.draw.line(
                        connections, (*color, alpha),
                        (x1 - GAME_W, y1), (x2 - GAME_W, y2), thickness,
                    )
        self.screen.blit(connections, (GAME_W, 0))

        for li in range(len(layer_values)):
            brights = layer_brights[li]
            for j, (x, y) in enumerate(coords[li]):
                r = 5
                b = float(brights[j]) if j < len(brights) else 0.0
                base = 35 + int(160 * b)
                color = (base, base, min(255, base + 25))
                pygame.draw.circle(self.screen, NEURON_BG, (x, y), r)
                pygame.draw.circle(self.screen, color, (x, y), max(1, r - 2))
                pygame.draw.circle(self.screen, NEURON_BORDER, (x, y), r, 1)

        # ------------------------------------------------ выход-ценность
        out_vals = np.asarray(snap.output_values)
        valid_mask = np.asarray(snap.valid_mask, dtype=bool)
        action_mask = np.asarray(snap.action_mask, dtype=bool)
        finite_valid = valid_mask & np.isfinite(out_vals)
        valid_q = out_vals[finite_valid]
        if valid_q.size:
            q_low, q_high = float(valid_q.min()), float(valid_q.max())
        else:
            q_low, q_high = 0.0, 1.0

        value_color = self._q_color(snap.chosen_value, q_low, q_high)
        pygame.draw.circle(self.screen, NEURON_BG, (value_x, value_y), 12)
        pygame.draw.circle(self.screen, value_color, (value_x, value_y), 10)
        pygame.draw.circle(self.screen, NEURON_BORDER, (value_x, value_y), 12, 1)
        mark = self.text("V", (15, 15, 15), 10)
        self.screen.blit(mark, mark.get_rect(center=(value_x, value_y)))

        # ------------------------------------- сетка оценок всех укладок
        cell = 18
        grid_x = panel_x + 235
        grid_y = 752
        grid_label = self.text("ценность всех укладок", (150, 150, 170), 10)
        self.screen.blit(grid_label, (panel_x, 746))

        for rotation in range(4):
            for column in range(COLS):
                action = rotation * COLS + column
                q = float(out_vals[action]) if action < out_vals.size else float("-inf")
                is_valid = bool(valid_mask[action]) if action < valid_mask.size else False
                allowed = bool(action_mask[action]) if action < action_mask.size else True
                chosen = action == snap.chosen_action
                rect = pygame.Rect(grid_x + column * cell,
                                   grid_y + rotation * cell, cell - 1, cell - 1)
                if not is_valid or not np.isfinite(q):
                    pygame.draw.rect(self.screen, (32, 32, 40), rect)
                    pygame.draw.line(self.screen, (80, 80, 95),
                                     (rect.x + 3, rect.y + 3),
                                     (rect.right - 3, rect.bottom - 3), 1)
                    pygame.draw.line(self.screen, (80, 80, 95),
                                     (rect.x + 3, rect.bottom - 3),
                                     (rect.right - 3, rect.y + 3), 1)
                else:
                    color = self._q_color(q, q_low, q_high)
                    if not allowed:
                        color = tuple(int(c * 0.38 + 38 * 0.62) for c in color)
                    pygame.draw.rect(self.screen, color, rect)
                    if chosen:
                        pygame.draw.rect(self.screen, CHOSEN_COLOR, rect, 2)
                if chosen:
                    value = self.text(f"{q:+.1f}", (20, 20, 20), 9)
                    self.screen.blit(value, value.get_rect(center=rect.center))

        for rotation in range(4):
            lbl = self.text(str(rotation), (150, 150, 170), 9)
            self.screen.blit(lbl, (grid_x - 12, grid_y + rotation * cell + 3))
        for column in range(COLS):
            lbl = self.text(str(column), (150, 150, 170), 9)
            self.screen.blit(lbl, (grid_x + column * cell + 5, grid_y - 16))

        # --------------------------------------------------------- подписи
        names = ["признаки", "скр. 1", "скр. 2", "скр. 3", "ценность"]
        for li, name in enumerate(names[:len(coords)]):
            lbl = self.text(name, TEXT_COLOR, 10)
            x = value_x if li == len(coords) - 1 else int(xs[li])
            self.screen.blit(lbl, (x - lbl.get_width() // 2, 715))

        decision = (f"ход: поворот {snap.rotation} · колонка {snap.column} · "
                    f"V {snap.chosen_value:+.2f}")
        self.screen.blit(self.text(decision, CHOSEN_COLOR, 13), (panel_x, 845))
        legend = ("цвет = ценность · крестик = невалидно · "
                  "жёлтая рамка = выбор")
        self.screen.blit(self.text(legend, (120, 120, 140), 9), (panel_x, 866))

        pygame.draw.line(self.screen, WEIGHT_POS, (panel_x, 895),
                         (panel_x + 20, 895), 2)
        self.screen.blit(self.text("вес +", (140, 140, 155), 9),
                         (panel_x + 25, 889))
        pygame.draw.line(self.screen, WEIGHT_NEG, (panel_x + 85, 895),
                         (panel_x + 105, 895), 2)
        self.screen.blit(self.text("вес −", (140, 140, 155), 9),
                         (panel_x + 110, 889))
        self.screen.blit(self.text("яркость связи = сигнал", (100, 100, 115), 9),
                         (panel_x + 175, 889))
        self.screen.blit(
            self.text("ценность считается отдельным проходом для каждой укладки",
                      (85, 85, 100), 9),
            (panel_x, 918),
        )
        if self.shield:
            self.screen.blit(
                self.text("тусклые клетки отсечены эвристическим щитом",
                          (85, 85, 100), 9),
                (panel_x, 936),
            )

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
