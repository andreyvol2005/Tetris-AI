"""Обучение afterstate-CNN: имитация El-Tetris, затем TD fine-tuning."""
from __future__ import annotations

import argparse
import random
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .agent import AfterstateAgent, AgentConfig
from .expert import apply_placement, rank_actions
from .game import GameConfig, TetrisGame
from .state import encode_afterstate


def candidate_states(game: TetrisGame, ranked, limit: int = 5):
    items = []
    states = []
    for item in ranked[:limit]:
        placement = game.placement(item.action)
        if placement is None:
            continue
        board, cleared = apply_placement(game.board, placement, game.current)
        states.append(encode_afterstate(board, cleared))
        items.append(item)
    return items, states


def collect_teacher_data(episodes: int, max_pieces: int, seed: int, top_k: int):
    states, targets = [], []
    for episode in range(episodes):
        game = TetrisGame(GameConfig(max_pieces=max_pieces), random.Random(seed + episode))
        while not game.done:
            ranked = rank_actions(game)
            if not ranked:
                break
            items, encoded = candidate_states(game, ranked, top_k)
            for item, state in zip(items, encoded):
                states.append(state.astype(np.float16))
                targets.append(item.score)
            result = game.step(ranked[0].action)
            if result.done:
                break
    if not states:
        raise RuntimeError("El-Tetris не собрал обучающие примеры")
    return np.stack(states), np.asarray(targets, dtype=np.float32)


@torch.no_grad()
def choose_action(agent: AfterstateAgent, game: TetrisGame, epsilon: float,
                  rng: random.Random, top_k: int):
    ranked = rank_actions(game)
    if not ranked:
        raise RuntimeError("Для текущей фигуры нет допустимых размещений")
    items, states = candidate_states(game, ranked, top_k)
    if rng.random() < epsilon:
        return rng.choice(items).action
    values = agent.value_batch(np.stack(states))
    return items[int(np.argmax(values))].action


@torch.no_grad()
def evaluate(agent: AfterstateAgent, games: int, max_pieces: int, seed: int, top_k: int):
    results = []
    for i in range(games):
        game = TetrisGame(GameConfig(max_pieces=max_pieces), random.Random(seed + i))
        while not game.done:
            action = choose_action(agent, game, 0.0, random.Random(seed + i), top_k)
            result = game.step(action)
            if result.done:
                break
        results.append((game.lines, game.score, game.pieces))
    return results


def main():
    parser = argparse.ArgumentParser(description="Train the afterstate Tetris CNN")
    parser.add_argument("--steps", type=int, default=100000, help="TD fine-tuning updates")
    parser.add_argument("--pretrain-steps", type=int, default=12000)
    parser.add_argument("--teacher-episodes", type=int, default=40)
    parser.add_argument("--teacher-pieces", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--capacity", type=int, default=12000)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--target-sync", type=int, default=1000)
    parser.add_argument("--eval-every", type=int, default=10000)
    parser.add_argument("--eval-games", type=int, default=10)
    parser.add_argument("--max-pieces", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--epsilon-start", type=float, default=0.25)
    parser.add_argument("--epsilon-end", type=float, default=0.03)
    parser.add_argument("--epsilon-decay", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    agent = AfterstateAgent(AgentConfig(lr=args.lr, gamma=args.gamma, device=args.device))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_path = args.output_dir / "best_afterstate.pt"
    last_path = args.output_dir / "last_afterstate.pt"

    print("Stage 1/2: собираю демонстрации El-Tetris...", flush=True)
    data_x, data_y = collect_teacher_data(
        args.teacher_episodes, args.teacher_pieces, args.seed, args.top_k
    )
    print(f"Демонстраций-кандидатов: {len(data_x):,}; вход: 5×20×10; выход: оценка позиции")
    x = torch.as_tensor(data_x, dtype=torch.float32, device=agent.device)
    y = torch.as_tensor(data_y / 10.0, dtype=torch.float32, device=agent.device).unsqueeze(1)
    optimizer = agent.optimizer
    agent.net.train()
    started = time.time()
    for step in range(1, args.pretrain_steps + 1):
        indices = torch.randint(0, len(x), (min(args.batch, len(x)),), device=agent.device)
        prediction = agent.net(x[indices])
        loss = F.smooth_l1_loss(prediction, y[indices])
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(agent.net.parameters(), 5.0)
        optimizer.step()
        if step % 1000 == 0 or step == args.pretrain_steps:
            print(f"pretrain {step}/{args.pretrain_steps} | loss {loss.item():.5f}", flush=True)
    agent.sync_target()
    agent.save(last_path)

    print("Stage 2/2: TD fine-tuning с replay buffer...", flush=True)
    replay = deque(maxlen=args.capacity)
    game = TetrisGame(GameConfig(max_pieces=args.max_pieces), random.Random(args.seed + 1000))
    best_mean = -1.0
    agent.net.train()
    for step in range(1, args.steps + 1):
        if game.done:
            game = TetrisGame(
                GameConfig(max_pieces=args.max_pieces),
                random.Random(args.seed + 1000 + step),
            )
        ranked = rank_actions(game)
        items, states = candidate_states(game, ranked, args.top_k)
        if not items:
            game.done = True
            continue
        if rng.random() < args.epsilon_start + (args.epsilon_end - args.epsilon_start) * min(1.0, step / max(1, args.epsilon_decay)):
            chosen = rng.choice(items)
        else:
            vals = agent.value_batch(np.stack(states))
            chosen = items[int(np.argmax(vals))]
        placement_state = states[items.index(chosen)].astype(np.float16)
        result = game.step(chosen.action)

        result_done = result.done
        next_value = 0.0
        if not result_done:
            next_ranked = rank_actions(game)
            _, next_states = candidate_states(game, next_ranked, args.top_k)
            if next_states:
                next_tensor = torch.as_tensor(
                    np.stack(next_states), dtype=torch.float32, device=agent.device
                )
                with torch.no_grad():
                    next_value = float(agent.target(next_tensor).max().item())
            else:
                result_done = True

        # Храним max target-Q следующего afterstate по всем кандидатам.
        replay.append((placement_state, float(result.reward) / 10.0, next_value, result_done))
        if len(replay) >= args.warmup:
            batch = random.sample(replay, min(args.batch, len(replay)))
            states_b, rewards_b, next_values_b, dones_b = zip(*batch)
            s = torch.as_tensor(np.stack(states_b), dtype=torch.float32, device=agent.device)
            r = torch.as_tensor(rewards_b, dtype=torch.float32, device=agent.device).unsqueeze(1)
            next_values = torch.as_tensor(next_values_b, dtype=torch.float32, device=agent.device).unsqueeze(1)
            d = torch.as_tensor(dones_b, dtype=torch.float32, device=agent.device).unsqueeze(1)
            q = agent.net(s)
            with torch.no_grad():
                target = r + args.gamma * next_values * (1.0 - d)
            td_loss = F.smooth_l1_loss(q, target)
            optimizer.zero_grad()
            td_loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.net.parameters(), 5.0)
            optimizer.step()
        else:
            td_loss = None

        if step % args.target_sync == 0:
            agent.sync_target()
        if step % 1000 == 0:
            loss_value = f"{td_loss.item():.5f}" if td_loss is not None else "warmup"
            print(f"step {step}/{args.steps} | td_loss {loss_value} | replay {len(replay)} | "
                  f"lines {game.lines} | pieces {game.pieces}", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            results = evaluate(agent, args.eval_games, args.max_pieces, 200000 + step, args.top_k)
            line_values = [row[0] for row in results]
            mean_lines = float(np.mean(line_values))
            print(f"EVAL step {step}: mean_lines={mean_lines:.2f} | "
                  f"games={line_values} | mean_pieces={np.mean([r[2] for r in results]):.1f}",
                  flush=True)
            agent.save(last_path)
            if mean_lines > best_mean:
                best_mean = mean_lines
                agent.save(best_path)
                print(f"New best checkpoint: {best_path} ({best_mean:.2f} lines)", flush=True)
    agent.save(last_path)
    if not best_path.exists():
        agent.save(best_path)
    print(f"Готово. Лучшая проверка: {best_mean:.2f} линий; модель: {best_path}")


if __name__ == "__main__":
    main()
