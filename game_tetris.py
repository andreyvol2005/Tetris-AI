"""Классический «Тетрис» на PyGame.

Стиль взят у «Змейки» (плоские яркие квадраты с тёмной обводкой), но сами
элементы змейки не используются: фон, кнопка, иконка и звуки нарисованы
и сгенерированы здесь, а блоки фигур — свои, в холодной палитре.

Запуск:
    python game_tetris.py

Управление:
    ←  →   — двигать фигуру
    ↑ / X  — поворот
    ↓      — ускоренное падение
    Пробел — мгновенное падение
    P      — пауза
    R      — новая игра
"""

import io
import math
import wave
from pathlib import Path
from random import shuffle

import pygame
import pygame.freetype

ASSETS = Path(__file__).resolve().parent / "assets"
RECORD_FILE = Path(__file__).resolve().parent / "record"

HEIGHT = 1000
CELL = 45
COLS, ROWS = 10, 20
BOARD_W, BOARD_H = COLS * CELL, ROWS * CELL
BOARD_X = 30
BOARD_Y = 60

# Правая колонка по ширине окошка «Следующая» (240 px): от 510 до 750.
RIGHT_X = BOARD_X + BOARD_W + 30  # 510
PANEL_W = 240
WIDTH = RIGHT_X + PANEL_W + 30    # 780

PREVIEW_RECT = pygame.Rect(RIGHT_X, 60, PANEL_W, 190)
REPLAY_RECT = pygame.Rect(RIGHT_X + PANEL_W - 100, 12, 100, 38)

# Формы фигур: единица — заполненная клетка.
SHAPES = {
    "I": [[0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [0, 0, 0, 0]],
    "O": [[1, 1], [1, 1]],
    "T": [[0, 1, 0], [1, 1, 1], [0, 0, 0]],
    "S": [[0, 1, 1], [1, 1, 0], [0, 0, 0]],
    "Z": [[1, 1, 0], [0, 1, 1], [0, 0, 0]],
    "J": [[1, 0, 0], [1, 1, 1], [0, 0, 0]],
    "L": [[0, 0, 1], [1, 1, 1], [0, 0, 0]],
}

# Своя палитра: холодные синие, фиолетовые и бирюзовые тона.
COLORS = {
    "I": (86, 204, 232),
    "O": (248, 208, 92),
    "T": (178, 132, 235),
    "S": (126, 211, 145),
    "Z": (240, 112, 138),
    "J": (104, 146, 235),
    "L": (246, 160, 96),
}

DAS = 0.16          # задержка перед автоповтором сдвига, сек
ARR = 0.05          # интервал автоповтора, сек
SOFT_INTERVAL = 0.05
CLEAR_TIME = 0.28   # длительность вспышки собранной линии
POINTS = (0, 100, 300, 500, 800)


def shade(color, factor):
    """Чуть светлее или темнее исходного цвета."""
    return tuple(max(0, min(255, int(channel * factor))) for channel in color)


def rotate_cw(matrix):
    """Поворот квадратной матрицы на 90 градусов по часовой стрелке."""
    size = len(matrix)
    return [[matrix[size - 1 - y][x] for y in range(size)] for x in range(size)]


def load_record():
    if RECORD_FILE.exists():
        try:
            return int(RECORD_FILE.read_text().strip() or 0)
        except ValueError:
            return 0
    RECORD_FILE.write_text("0")
    return 0


def render_text(ft_font, text, color, size):
    """Рендерит текст через pygame.freetype заданного размера."""
    surf, _ = ft_font.render(text, fgcolor=color, size=size)
    return surf


# ---------- собственное оформление ----------

def make_background():
    """Свой фон: тёмный сине-фиолетовый градиент, свечение и сетка точек."""
    bg = pygame.Surface((WIDTH, HEIGHT))
    top, bottom = (16, 14, 36), (38, 30, 74)
    for y in range(HEIGHT):
        t = y / (HEIGHT - 1)
        color = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        pygame.draw.line(bg, color, (0, y), (WIDTH, y))

    glow = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
    cx, cy = BOARD_X + BOARD_W // 2, BOARD_Y + BOARD_H // 2
    for radius in range(520, 30, -12):
        alpha = int(2 + 24 * (1 - radius / 520))
        pygame.draw.circle(glow, (98, 78, 215, alpha), (cx, cy), radius)
    bg.blit(glow, (0, 0))

    for x in range(20, WIDTH, 40):
        for y in range(20, HEIGHT, 40):
            pygame.draw.circle(bg, (48, 42, 90), (x, y), 1)
    return bg


def make_icon():
    """Иконка окна — фигура T из тех же блоков."""
    icon = pygame.Surface((32, 32), pygame.SRCALPHA)
    for x, y in ((1, 0), (0, 1), (1, 1), (2, 1)):
        draw_block(icon, 1 + x * 10, 6 + y * 10, COLORS["T"], 10)
    return icon


def build_sound(notes, volume=0.25, rate=44100):
    """Синтезирует короткий звук из последовательности нот (частота, мс)."""
    frames = bytearray()
    for freq, ms in notes:
        count = int(rate * ms / 1000)
        for i in range(count):
            envelope = min(1.0, i / (0.004 * rate)) * (1.0 - i / count) ** 1.6
            value = int(volume * envelope * 32767 * math.sin(2 * math.pi * freq * i / rate))
            frames += value.to_bytes(2, "little", signed=True)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(bytes(frames))
    buffer.seek(0)
    return buffer


def make_sounds():
    try:
        return {
            "drop": pygame.mixer.Sound(build_sound([(150, 55)], volume=0.10)),
            "clear": pygame.mixer.Sound(build_sound([(523, 55), (659, 55), (784, 90)])),
            "tetris": pygame.mixer.Sound(build_sound([(523, 45), (659, 45), (784, 45), (1047, 120)])),
            "level": pygame.mixer.Sound(build_sound([(659, 50), (880, 50), (1175, 110)])),
            "over": pygame.mixer.Sound(build_sound([(392, 150), (330, 150), (262, 320)])),
        }
    except pygame.error:
        return {}


def draw_block(surface, px, py, color, size=CELL):
    """Клетка в стиле блоков змейки: ровный яркий квадрат с тёмной обводкой."""
    rect = pygame.Rect(px, py, size, size)
    pygame.draw.rect(surface, shade(color, 0.5), rect)
    pygame.draw.rect(surface, color, rect.inflate(-4, -4))


def draw_ghost(surface, px, py, color):
    """Контур фигуры в месте падения."""
    rect = pygame.Rect(px + 3, py + 3, CELL - 6, CELL - 6)
    pygame.draw.rect(surface, (24, 20, 48), rect)
    pygame.draw.rect(surface, shade(color, 0.7), rect, 2)


def draw_panel(surface, rect, radius=10):
    """Полупрозрачная панель с подсвеченной рамкой."""
    panel = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(panel, (24, 20, 48, 200), panel.get_rect(), border_radius=radius)
    surface.blit(panel, rect.topleft)
    pygame.draw.rect(surface, (96, 86, 160), rect, 2, border_radius=radius)


def draw_board_frame(surface):
    rect = pygame.Rect(BOARD_X, BOARD_Y, BOARD_W, BOARD_H)
    pygame.draw.rect(surface, (13, 11, 30), rect)
    for i in range(1, COLS):
        x = BOARD_X + i * CELL
        pygame.draw.line(surface, (32, 28, 60), (x, BOARD_Y), (x, BOARD_Y + BOARD_H))
    for j in range(1, ROWS):
        y = BOARD_Y + j * CELL
        pygame.draw.line(surface, (32, 28, 60), (BOARD_X, y), (BOARD_X + BOARD_W, y))
    pygame.draw.rect(surface, (108, 94, 200), rect, 2)


def draw_replay_button(surface, ft_font, mouse_pos):
    """Своя кнопка «Заново»."""
    hover = REPLAY_RECT.collidepoint(mouse_pos)
    fill = (150, 120, 240) if hover else (120, 92, 210)
    pygame.draw.rect(surface, shade(fill, 0.45), REPLAY_RECT, border_radius=8)
    pygame.draw.rect(surface, fill, REPLAY_RECT.inflate(-4, -4), border_radius=6)
    text = render_text(ft_font, "Заново", "white", 18)
    surface.blit(text, text.get_rect(center=REPLAY_RECT.center))


class Piece:
    def __init__(self, kind):
        self.kind = kind
        self.matrix = [row[:] for row in SHAPES[kind]]
        self.x = (COLS - len(self.matrix)) // 2
        self.y = 0

    def cells(self, px=None, py=None):
        px = self.x if px is None else px
        py = self.y if py is None else py
        return [
            (px + x, py + y)
            for y, row in enumerate(self.matrix)
            for x, value in enumerate(row)
            if value
        ]


class Tetris:
    def __init__(self, sounds=None):
        self.sounds = sounds or {}
        self.best = load_record()
        self.reset()

    def play(self, name):
        sound = self.sounds.get(name)
        if sound is not None:
            sound.play()

    # ---------- новая игра ----------

    def reset(self):
        self.grid = [[None] * COLS for _ in range(ROWS)]
        self.queue = []
        self.refill()
        self.next_kind = self.queue.pop(0)
        self.score = 0
        self.lines = 0
        self.level = 1
        self.piece = None
        self.clear_rows = []
        self.clear_timer = 0.0
        self.game_over = False
        self.paused = False
        self.drop_timer = 0.0
        self.soft_timer = 0.0
        self.h_timer = 0.0
        self.h_repeating = False
        self.last_dir = 0
        self.spawn()

    def refill(self):
        while len(self.queue) < 7:
            bag = list(SHAPES)
            shuffle(bag)
            self.queue.extend(bag)

    def spawn(self):
        kind = self.next_kind
        self.refill()
        self.next_kind = self.queue.pop(0)
        self.piece = Piece(kind)
        if self.collides(self.piece.matrix, self.piece.x, self.piece.y):
            self.game_over = True
            self.play("over")

    # ---------- правила ----------

    def collides(self, matrix, px, py):
        for y, row in enumerate(matrix):
            for x, value in enumerate(row):
                if not value:
                    continue
                bx, by = px + x, py + y
                if bx < 0 or bx >= COLS or by >= ROWS:
                    return True
                if by >= 0 and self.grid[by][bx] is not None:
                    return True
        return False

    def move(self, dx, dy):
        if self.piece is None:
            return False
        nx, ny = self.piece.x + dx, self.piece.y + dy
        if self.collides(self.piece.matrix, nx, ny):
            return False
        self.piece.x, self.piece.y = nx, ny
        return True

    def rotate(self):
        if self.piece is None:
            return
        rotated = rotate_cw(self.piece.matrix)
        kicks = ((0, 0), (-1, 0), (1, 0), (-2, 0), (2, 0),
                 (0, -1), (-1, -1), (1, -1), (0, -2))
        for dx, dy in kicks:
            if not self.collides(rotated, self.piece.x + dx, self.piece.y + dy):
                self.piece.matrix = rotated
                self.piece.x += dx
                self.piece.y += dy
                return

    def ghost_y(self):
        y = self.piece.y
        while not self.collides(self.piece.matrix, self.piece.x, y + 1):
            y += 1
        return y

    def hard_drop(self):
        if self.piece is None:
            return
        distance = 0
        while self.move(0, 1):
            distance += 1
        self.add_score(distance * 2)
        if distance:
            self.play("drop")
        self.lock()

    def lock(self):
        if self.piece is None:
            return
        above_board = False
        for bx, by in self.piece.cells():
            if by < 0:
                above_board = True
            else:
                self.grid[by][bx] = self.piece.kind
        self.piece = None
        if above_board:
            self.game_over = True
            self.play("over")
            return

        full = [y for y in range(ROWS) if all(self.grid[y])]
        if full:
            self.clear_rows = full
            self.clear_timer = CLEAR_TIME
            self.add_score(POINTS[len(full)] * self.level)
            self.lines += len(full)
            old_level = self.level
            self.level = 1 + self.lines // 10
            if self.level > old_level:
                self.play("level")
            else:
                self.play("tetris" if len(full) == 4 else "clear")
        else:
            self.spawn()

    def finish_clear(self):
        rows = set(self.clear_rows)
        remaining = [row for y, row in enumerate(self.grid) if y not in rows]
        while len(remaining) < ROWS:
            remaining.insert(0, [None] * COLS)
        self.grid = remaining
        self.clear_rows = []
        self.clear_timer = 0.0
        self.spawn()

    def add_score(self, points):
        self.score += points
        if self.score > self.best:
            self.best = self.score
            try:
                RECORD_FILE.write_text(str(self.best))
            except OSError:
                pass

    def speed(self):
        return max(0.07, 0.8 * 0.85 ** (self.level - 1))

    # ---------- один кадр игры ----------

    def update(self, dt, keys):
        if self.paused or self.game_over:
            return

        if self.clear_rows:
            self.clear_timer -= dt
            if self.clear_timer <= 0:
                self.finish_clear()
            return

        direction = 0
        if keys[pygame.K_LEFT] or keys[pygame.K_a]:
            direction = -1
        elif keys[pygame.K_RIGHT] or keys[pygame.K_d]:
            direction = 1

        if direction != self.last_dir:
            self.last_dir = direction
            self.h_timer = 0.0
            self.h_repeating = False
            if direction:
                self.move(direction, 0)
        elif direction:
            self.h_timer += dt
            if not self.h_repeating and self.h_timer >= DAS:
                self.h_repeating = True
                self.h_timer = 0.0
                self.move(direction, 0)
            elif self.h_repeating:
                while self.h_timer >= ARR:
                    self.h_timer -= ARR
                    self.move(direction, 0)

        if keys[pygame.K_DOWN] or keys[pygame.K_s]:
            self.soft_timer += dt
            while self.soft_timer >= SOFT_INTERVAL:
                self.soft_timer -= SOFT_INTERVAL
                if self.move(0, 1):
                    self.add_score(1)
                else:
                    self.soft_timer = 0.0
                    break
        else:
            self.soft_timer = 0.0

        self.drop_timer += dt
        speed = self.speed()
        while self.drop_timer >= speed:
            self.drop_timer -= speed
            if not self.move(0, 1):
                self.lock()
                break

    # ---------- отрисовка ----------

    def draw(self, surface, ft_font, mouse_pos):
        for y in range(ROWS):
            for x in range(COLS):
                kind = self.grid[y][x]
                if kind:
                    draw_block(surface, BOARD_X + x * CELL, BOARD_Y + y * CELL, COLORS[kind])

        if self.piece is not None:
            color = COLORS[self.piece.kind]
            for bx, by in self.piece.cells(self.piece.x, self.ghost_y()):
                if by >= 0:
                    draw_ghost(surface, BOARD_X + bx * CELL, BOARD_Y + by * CELL, color)
            for bx, by in self.piece.cells():
                if by >= 0:
                    draw_block(surface, BOARD_X + bx * CELL, BOARD_Y + by * CELL, color)

        if self.clear_rows:
            alpha = int(200 * max(0.0, self.clear_timer / CLEAR_TIME))
            flash = pygame.Surface((BOARD_W, CELL), pygame.SRCALPHA)
            flash.fill((255, 255, 255, alpha))
            for y in self.clear_rows:
                surface.blit(flash, (BOARD_X, BOARD_Y + y * CELL))

        self.draw_hud(surface, ft_font, mouse_pos)

    def draw_hud(self, surface, ft_font, mouse_pos):
        draw_replay_button(surface, ft_font, mouse_pos)

        draw_panel(surface, PREVIEW_RECT)
        label = render_text(ft_font, "Следующая", (222, 218, 255), 20)
        surface.blit(label, label.get_rect(center=(PREVIEW_RECT.centerx, PREVIEW_RECT.y + 24)))
        self.draw_preview(surface, PREVIEW_RECT)

        x0 = RIGHT_X
        x1 = RIGHT_X + PANEL_W

        score_text = render_text(ft_font, f"Счёт: {self.score}", "white", 32)
        record_text = render_text(ft_font, f"Рекорд: {self.best}", "white", 32)
        surface.blit(score_text, (x0, 280))
        surface.blit(record_text, (x0, 335))

        lines_text = render_text(ft_font, f"Линии: {self.lines}", (222, 218, 255), 20)
        level_text = render_text(ft_font, f"Уровень: {self.level}", (222, 218, 255), 20)
        surface.blit(lines_text, (x0, 400))
        surface.blit(level_text, (x0, 434))

        pygame.draw.line(surface, (70, 62, 120), (x0, 480), (x1, 480), 2)
        for i, line in enumerate((
            "Стрелки / WASD",
            "↑ / X — поворот",
            "Пробел — сброс",
            "P — пауза, R — сброс",
        )):
            hint = render_text(ft_font, line, (186, 180, 230), 18)
            surface.blit(hint, (x0, 505 + i * 32))

        if self.game_over:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((10, 8, 25, 180))
            surface.blit(overlay, (0, 0))
            title = render_text(ft_font, "Игра окончена", "white", 64)
            surface.blit(title, title.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 60)))
            result = render_text(ft_font, f"Счёт: {self.score}", (210, 205, 250), 32)
            surface.blit(result, result.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 10)))
            again = render_text(ft_font, "R или кнопка Заново — новая игра", (190, 185, 230), 20)
            surface.blit(again, again.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 70)))
        elif self.paused:
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((10, 8, 25, 170))
            surface.blit(overlay, (0, 0))
            title = render_text(ft_font, "Пауза", "white", 64)
            surface.blit(title, title.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 40)))
            again = render_text(ft_font, "P — продолжить", (200, 195, 240), 20)
            surface.blit(again, again.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 30)))

    def draw_preview(self, surface, panel):
        if not self.next_kind:
            return
        matrix = SHAPES[self.next_kind]
        color = COLORS[self.next_kind]
        size = 28
        cells = [(x, y) for y, row in enumerate(matrix) for x, v in enumerate(row) if v]
        min_x = min(c[0] for c in cells)
        max_x = max(c[0] for c in cells)
        min_y = min(c[1] for c in cells)
        max_y = max(c[1] for c in cells)
        width = (max_x - min_x + 1) * size
        height = (max_y - min_y + 1) * size
        ox = panel.centerx - width // 2 - min_x * size
        oy = panel.y + 115 - height // 2 - min_y * size
        for x, y in cells:
            draw_block(surface, ox + x * size, oy + y * size, color, size)


def main():
    pygame.mixer.pre_init(44100, -16, 1, 512)
    pygame.init()
    pygame.freetype.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Тетрис")
    pygame.display.set_icon(make_icon())

    bg = make_background()
    sounds = make_sounds()

    ft_font = pygame.freetype.Font(str(ASSETS / "font.otf"), 40)

    game = Tetris(sounds)
    clock = pygame.time.Clock()
    running = True

    while running:
        dt = min(clock.tick(60) / 1000.0, 0.1)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    game.reset()
                elif event.key == pygame.K_p and not game.game_over:
                    game.paused = not game.paused
                elif not game.paused and not game.game_over:
                    if event.key in (pygame.K_UP, pygame.K_x):
                        game.rotate()
                    elif event.key == pygame.K_SPACE:
                        game.hard_drop()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if REPLAY_RECT.collidepoint(event.pos):
                    game.reset()

        game.update(dt, pygame.key.get_pressed())

        screen.blit(bg, (0, 0))
        draw_board_frame(screen)
        game.draw(screen, ft_font, pygame.mouse.get_pos())
        pygame.display.update()

    pygame.quit()


if __name__ == "__main__":
    main()