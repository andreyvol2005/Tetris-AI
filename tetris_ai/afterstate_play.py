"""Запуск afterstate-CNN агента в Тетрисе."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pygame

from .agent import AfterstateAgent
from .expert import rank_actions
from .game import GameConfig, TetrisGame
from .render import PieceVisual, Renderer


def select_action(agent, game, top_k: int):
    ranked = rank_actions(game)
    if not ranked:
        return None, None
    candidates = ranked[:max(1, top_k)]
    states = []
    for item in candidates:
        placement = game.placement(item.action)
        from .expert import apply_placement
        from .state import encode_afterstate
        board, lines = apply_placement(game.board, placement, game.current)
        states.append(encode_afterstate(board, lines))
    values = agent.value_batch(__import__("numpy").stack(states))
    index = int(values.argmax())
    return candidates[index].action, candidates[index]


def main():
    parser = argparse.ArgumentParser(description="Play Tetris with the afterstate CNN")
    parser.add_argument("--model", type=Path, default=Path("models/best_afterstate.pt"))
    parser.add_argument("--speed", type=int, default=5, help="placements per second")
    parser.add_argument("--episodes", type=int, default=3, help="0 means infinite")
    parser.add_argument("--max-pieces", type=int, default=0)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if not args.model.exists():
        raise SystemExit(f"Модель не найдена: {args.model}. Сначала выполните python train.py")
    agent = AfterstateAgent.load(args.model, args.device)
    renderer = Renderer(show_network=False, headless=args.headless)
    clock = pygame.time.Clock()
    games = 0
    best_score = 0
    try:
        while args.episodes == 0 or games < args.episodes:
            seed = args.seed + games if args.seed is not None else None
            game = TetrisGame(
                GameConfig(max_pieces=args.max_pieces),
                random.Random(seed) if seed is not None else random.Random(),
            )
            paused = False
            while not game.done:
                events = renderer.pump()
                if events is None:
                    return
                for event in events:
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                        paused = not paused
                if paused:
                    renderer.draw(game, best_score, "ИИ · пауза", paused=True)
                    clock.tick(30)
                    continue
                action, item = select_action(agent, game, args.top_k)
                if item is None:
                    break
                placement = game.placement(action)
                piece = PieceVisual(game.current, placement.matrix, placement.x, placement.y)
                renderer.draw(game, best_score,
                              f"Afterstate CNN · поворот {placement.rotation} · колонка {placement.column}",
                              piece=piece)
                game.step(action)
                clock.tick(max(1, args.speed))
            games += 1
            best_score = max(best_score, game.score)
            print(f"Игра {games}: счёт {game.score}, линии {game.lines}, фигур {game.pieces}")
            renderer.draw(game, best_score, "ИИ")
            if not args.headless and not renderer.wait_click():
                break
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
