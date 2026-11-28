"""Запуск afterstate-CNN агента в Тетрисе."""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import pygame
import numpy as np

from .agent import AfterstateAgent
from .expert import rank_actions
from .game import GameConfig, TetrisGame
from .render import PieceVisual, Renderer


def select_action(agent, game, top_k: int):
    ranked = rank_actions(game)
    if not ranked:
        return None, None, None
    candidates = ranked[:max(1, top_k)]
    values, q_all = agent.evaluate_ranked(game, candidates)
    if values.size == 0:
        return None, None, None
    index = int(values.argmax())
    chosen = candidates[index]
    evaluated_mask = np.isfinite(q_all)
    snapshot = agent.snapshot(game, chosen.action, q_all, evaluated_mask)
    return chosen.action, chosen, snapshot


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
    renderer = Renderer(show_network=True, headless=args.headless)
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
            snapshot = None
            while not game.done:
                events = renderer.pump()
                if events is None:
                    return
                for event in events:
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                        paused = not paused
                if paused:
                    renderer.draw(game, best_score, "ИИ · пауза", snapshot=snapshot, paused=True)
                    clock.tick(30)
                    continue
                action, item, snapshot = select_action(agent, game, args.top_k)
                if item is None:
                    break
                placement = game.placement(action)
                piece = PieceVisual(game.current, placement.matrix, placement.x, placement.y)
                renderer.draw(game, best_score,
                              f"Afterstate CNN · поворот {placement.rotation} · колонка {placement.column}",
                              piece=piece, snapshot=snapshot)
                game.step(action)
                clock.tick(max(1, args.speed))
            games += 1
            best_score = max(best_score, game.score)
            print(f"Игра {games}: счёт {game.score}, линии {game.lines}, фигур {game.pieces}")
            renderer.draw(game, best_score, "ИИ", snapshot=snapshot)
            if not args.headless and not renderer.wait_click():
                break
    finally:
        renderer.close()


if __name__ == "__main__":
    main()
