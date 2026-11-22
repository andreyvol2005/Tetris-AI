"""Просмотр игры обученного afterstate-агента.

Запуск:
    python play.py                    # модель по умолчанию, 2 фигуры/с
    python play.py --speed 8          # быстрее
    python play.py --episodes 0       # бесконечно, до закрытия окна
    python play.py --no-network       # без панели нейросети
    python play.py --shield           # включить эвристический щит
    python play.py --human            # запустить оригинальный game_tetris.py
    python play.py --headless --episodes 1 --max-pieces 50   # проверка без окна
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pygame

from tetris_ai.agent import AfterstateAgent
from tetris_ai.game import GameConfig, TetrisGame
from tetris_ai.policy import choose_action
from tetris_ai.render import PieceVisual, Renderer

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
BEST_FILE = ROOT / "record"

SPEEDS = (1.0, 2.0, 4.0, 8.0, 16.0, 30.0)


def read_best() -> int:
    try:
        return int(BEST_FILE.read_text().strip())
    except (OSError, ValueError):
        return 0


def write_best(value: int) -> None:
    BEST_FILE.write_text(str(value), encoding="utf-8")


def load_agent(path: Path, device: str) -> AfterstateAgent:
    if not path.exists():
        raise SystemExit(f"Модель не найдена: {path}. Сначала запустите train.py")
    return AfterstateAgent.load(path, device=device)


def animate_placement(renderer: Renderer, game: TetrisGame, placement,
                      snapshot, best: int, info: str, speed: float,
                      clock: pygame.time.Clock) -> bool:
    """Проиграть падение фигуры. False — окно закрыли."""
    kind = game.current
    frames = max(1, int(60 / max(1.0, speed)))
    start_x = game.spawn_x(placement.matrix)
    start_y = 0
    ghost = PieceVisual(kind, placement.matrix, placement.x, placement.y)

    for i in range(frames):
        events = renderer.pump()
        if events is None:
            return False
        t = (i + 1) / frames
        x = start_x + (placement.x - start_x) * min(1.0, t / 0.35)
        y = start_y + (placement.y - start_y) * max(0.0, (t - 0.35) / 0.65)
        piece = PieceVisual(kind, placement.matrix, x, y)
        renderer.draw(game, best, info, piece=piece, ghost=ghost,
                      snapshot=snapshot)
        clock.tick(60)
    return True


def run_agent(args: argparse.Namespace) -> None:
    cfg = GameConfig(max_pieces=args.max_pieces)
    agent = load_agent(args.model, args.device)
    renderer = Renderer(headless=args.headless,
                        show_network=not args.no_network, shield=args.shield)
    best = read_best()
    clock = pygame.time.Clock()
    speed = args.speed
    games = 0
    total_score = 0
    total_lines = 0
    snapshot = None

    try:
        while args.episodes == 0 or games < args.episodes:
            events = renderer.pump()
            if events is None:
                break
            game = TetrisGame(
                cfg,
                rng=(random.Random(args.seed + games)
                     if args.seed is not None else random.Random()),
            )
            done = False
            paused = False

            while not done:
                events = renderer.pump()
                if events is None:
                    return
                for event in events:
                    if event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_p:
                            paused = not paused
                        elif event.key == pygame.K_s:
                            idx = SPEEDS.index(speed) if speed in SPEEDS else 1
                            speed = SPEEDS[(idx + 1) % len(SPEEDS)]
                            print(f"Скорость: {speed:g} фигур/с")

                if paused:
                    renderer.draw(game, best, f"ИИ · пауза · {speed:g} ф/с",
                                  snapshot=snapshot, paused=True)
                    clock.tick(30)
                    continue

                action, q_all, action_mask = choose_action(
                    agent, game, shield=args.shield, top_k=args.shield_top)
                placement = game.placement(action)
                if placement is None:
                    break

                snapshot = (
                    None if args.no_network else
                    agent.snapshot(game, action, q_all, action_mask)
                )
                info = f"ИИ · фигура {game.pieces + 1} · {speed:g} ф/с"
                if not animate_placement(renderer, game, placement, snapshot,
                                         best, info, speed, clock):
                    return

                result = game.commit(placement)
                done = result.done
                if game.score > best:
                    best = game.score
                    write_best(best)

                if result.lines_cleared:
                    for alpha in (0.55, 0.25):
                        renderer.draw(game, best, info, snapshot=snapshot,
                                      flash=alpha)
                        clock.tick(30)

            games += 1
            total_score += game.score
            total_lines += game.lines
            print(f"Игра {games}: счёт {game.score}, линии {game.lines}, "
                  f"средний счёт {total_score / games:.0f}, "
                  f"средние линии {total_lines / games:.1f}")
            renderer.draw(game, best, "ИИ", snapshot=snapshot)
            if args.headless:
                continue
            if not renderer.wait_click():
                break
    finally:
        renderer.close()


def run_human() -> None:
    import game_tetris
    game_tetris.main()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Тетрис с ИИ или оригинальная игра")
    p.add_argument("--model", type=Path, default=None,
                   help="по умолчанию models/best_grid.pt")
    p.add_argument("--speed", type=float, default=2.0,
                   help="фигур в секунду (S переключает на лету)")
    p.add_argument("--episodes", type=int, default=3,
                   help="0 — играть бесконечно")
    p.add_argument("--max-pieces", type=int, default=0,
                   help="0 — без ограничения")
    p.add_argument("--shield", action="store_true",
                   help="разрешить сети выбирать только из top-k укладок учителя")
    p.add_argument("--shield-top", type=int, default=3)
    p.add_argument("--no-network", action="store_true",
                   help="не показывать панель нейросети")
    p.add_argument("--device", default="auto", help="cpu / cuda / mps / auto")
    p.add_argument("--headless", action="store_true",
                   help="без окна (для проверки и скриншотов)")
    p.add_argument("--seed", type=int, default=None,
                   help="фиксированное зерно генератора фигур")
    p.add_argument("--human", action="store_true",
                   help="запустить оригинальный game_tetris.py")
    args = p.parse_args()
    if args.model is None:
        args.model = MODELS / "best_grid.pt"
    return args


if __name__ == "__main__":
    args = parse_args()
    if args.human:
        run_human()
    else:
        run_agent(args)
