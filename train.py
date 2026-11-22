"""Обучение afterstate-агента в тетрисе.

Сеть учится оценивать доску после укладки. Есть две стадии:

1. Обучение с учителем на демонстрациях эвристики El-Tetris. Для каждой
   позиции перебираются все допустимые укладки, считается эвристическая
   оценка, и сеть учится предсказывать её по карте после укладки.
2. DQfD-дообучение: к ошибке на оценку учителя добавляется TD-ошибка
   (reward + γ·V(следующая укладка)). Это учит сеть смотреть на будущие
   линии, а не только на один шаг.

Запуск:
    python train.py
    python train.py --games 70 --pretrain-steps 8000 --td-steps 6000
    python train.py --td-steps 0              # только обучение с учителем
    python train.py --load models/best_grid.pt --td-steps 2000
    python train.py --device cpu --no-plot
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from tetris_ai.agent import AfterstateAgent, AgentConfig
from tetris_ai.expert import apply_placement, rank_actions
from tetris_ai.game import GameConfig, TetrisGame
from tetris_ai.policy import choose_action
from tetris_ai.state import encode_afterstate

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
SCORE_SCALE = 10.0


# --------------------------------------------------------------- данные
def collect_supervised(games: int, seed0: int, max_pieces: int):
    """Собрать пары (afterstate, оценка учителя) по партиям.

    Возвращает список партий, чтобы валидацию можно было сделать по
    целым партиям, а не по случайным кадрам.
    """
    per_game = []
    for episode in range(games):
        game = TetrisGame(GameConfig(max_pieces=max_pieces),
                          rng=random.Random(seed0 + episode))
        states: list[np.ndarray] = []
        targets: list[float] = []
        done = False
        while not done:
            ranked = rank_actions(game)
            if not ranked:
                break
            for item in ranked:
                placement = game.placement(item.action)
                if placement is None:
                    continue
                board, lines = apply_placement(game.board, placement, game.current)
                states.append(encode_afterstate(board, lines))
                targets.append(item.score / SCORE_SCALE)
            result = game.step(ranked[0].action)
            done = result.done
        if states:
            per_game.append((
                np.stack(states).astype(np.float16),
                np.asarray(targets, dtype=np.float32),
            ))
    return per_game


def collect_transitions(games: int, seed0: int, max_pieces: int):
    """Переходы учителя: afterstate, награда, следующий afterstate."""
    states, targets, rewards, next_states, dones = [], [], [], [], []
    for episode in range(games):
        game = TetrisGame(GameConfig(max_pieces=max_pieces),
                          rng=random.Random(seed0 + episode))
        previous = None
        done = False
        while not done:
            ranked = rank_actions(game)
            if not ranked:
                break
            item = ranked[0]
            placement = game.placement(item.action)
            board, lines = apply_placement(game.board, placement, game.current)
            encoded = encode_afterstate(board, lines)
            if previous is not None:
                states.append(previous[0])
                targets.append(previous[1])
                rewards.append(previous[2])
                next_states.append(encoded)
                dones.append(0.0)
            result = game.step(item.action)
            previous = (encoded, item.score / SCORE_SCALE,
                        result.reward / SCORE_SCALE)
            done = result.done
        if previous is not None:
            states.append(previous[0])
            targets.append(previous[1])
            rewards.append(previous[2])
            next_states.append(previous[0])
            dones.append(1.0)
    return (
        np.stack(states).astype(np.float16),
        np.asarray(targets, dtype=np.float32),
        np.asarray(rewards, dtype=np.float32),
        np.stack(next_states).astype(np.float16),
        np.asarray(dones, dtype=np.float32),
    )


# --------------------------------------------------------------- проверка
def evaluate(agent: AfterstateAgent, games: int, seed0: int,
             max_pieces: int = 1000, shield: bool = False,
             top_k: int = 3) -> dict:
    """Сыграть партии без исследования и собрать метрики."""
    lines, scores, pieces, heights = [], [], [], []
    for episode in range(games):
        game = TetrisGame(GameConfig(max_pieces=max_pieces),
                          rng=random.Random(seed0 + episode))
        done = False
        while not done:
            action, _, _ = choose_action(agent, game, shield=shield, top_k=top_k)
            result = game.step(action)
            done = result.done
        lines.append(game.lines)
        scores.append(game.score)
        pieces.append(game.pieces)
        heights.append(max(game.column_heights()))

    line_arr = np.asarray(lines, dtype=np.float32)
    score_arr = np.asarray(scores, dtype=np.float32)
    return {
        "lines_mean": float(line_arr.mean()),
        "lines_median": float(np.median(line_arr)),
        "lines_max": int(line_arr.max()),
        "score_mean": float(score_arr.mean()),
        "score_median": float(np.median(score_arr)),
        "score_max": int(score_arr.max()),
        "pieces_mean": float(np.mean(pieces)),
        "height_mean": float(np.mean(heights)),
        "over10": float((line_arr >= 10).mean() * 100.0),
        "over20": float((line_arr >= 20).mean() * 100.0),
        "over40": float((line_arr >= 40).mean() * 100.0),
        "lines": lines,
        "scores": scores,
    }


def evaluate_loss(agent: AfterstateAgent, states: np.ndarray,
                  targets: np.ndarray, batch: int = 2048):
    preds = []
    losses = []
    maes = []
    with torch.no_grad():
        for start in range(0, len(states), batch):
            x = torch.from_numpy(states[start:start + batch]).float().to(agent.device)
            y = torch.from_numpy(targets[start:start + batch]).unsqueeze(1).to(agent.device)
            pred = agent.net(x)
            losses.append(F.smooth_l1_loss(pred, y).item())
            maes.append((pred - y).abs().mean().item())
            preds.append(pred[:, 0].cpu().numpy())
    pred = np.concatenate(preds) if preds else np.zeros(0)
    corr = float(np.corrcoef(pred, targets)[0, 1]) if len(targets) > 1 else 0.0
    return float(np.mean(losses)), float(np.mean(maes)), corr


def format_eval(ev: dict) -> str:
    return (
        f"линии {ev['lines_mean']:.1f} (медиана {ev['lines_median']:.0f}, "
        f"макс {ev['lines_max']}, 10+ {ev['over10']:.0f}%, 20+ {ev['over20']:.0f}%) | "
        f"счёт {ev['score_mean']:.0f} (макс {ev['score_max']})"
    )


# --------------------------------------------------------------- график
def save_plot(history: list[dict], phase_boundary: int, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — график пропущен")
        return

    sup = [h for h in history
           if h["phase"] == "supervised" and h.get("sup_loss") is not None]
    td = [h for h in history if h["phase"] == "td"]
    evals = [h for h in history if h.get("eval_lines_mean") is not None]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.suptitle("Обучение afterstate-сети в «Тетрисе»", fontsize=13)

    ax = axes[0][0]
    if sup:
        ax.plot([h["step"] for h in sup], [h["sup_loss"] for h in sup],
                color="#7e57c2", linewidth=1.6, label="train")
        ax.plot([h["step"] for h in sup], [h["val_loss"] for h in sup],
                color="#ef6c00", linewidth=1.6, label="val")
    ax.set_title("Обучение с учителем")
    ax.set_xlabel("Шаг")
    ax.set_ylabel("SmoothL1")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[0][1]
    if td:
        ax.plot([h["step"] for h in td], [h["td_loss"] for h in td],
                color="#1565c0", linewidth=1.6, label="TD-ошибка")
        ax.plot([h["step"] for h in td], [h["sup_loss"] for h in td],
                color="#2e7d32", linewidth=1.2, label="якорь учителя")
    ax.set_title("DQfD-дообучение")
    ax.set_xlabel("Шаг TD-фазы")
    ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()

    def eval_step(row: dict) -> int:
        # Шаги TD-фазы начинаются заново, поэтому сдвигаем их за границу фаз.
        if row["phase"] == "td":
            return phase_boundary + int(row["step"])
        return int(row["step"])

    ax = axes[1][0]
    if evals:
        steps = [eval_step(h) for h in evals]
        ax.plot(steps, [h["eval_lines_mean"] for h in evals],
                color="#2e7d32", marker="o", linewidth=1.8, label="среднее")
        ax.plot(steps, [h["eval_lines_median"] for h in evals],
                color="#90a4ae", marker=".", linewidth=1.2, label="медиана")
    ax.axvline(phase_boundary, color="#ef6c00", linestyle="--", linewidth=1,
               label="переход к DQfD")
    ax.set_title("Проверка: собранные линии")
    ax.set_xlabel("Шаг обучения")
    ax.set_ylabel("Линии за партию")
    ax.grid(alpha=0.3)
    ax.legend()

    ax = axes[1][1]
    if evals:
        ax.plot([eval_step(h) for h in evals],
                [h["eval_score_mean"] for h in evals],
                color="#6a1b9a", marker="o", linewidth=1.8)
    ax.axvline(phase_boundary, color="#ef6c00", linestyle="--", linewidth=1)
    ax.set_title("Проверка: счёт")
    ax.set_xlabel("Шаг обучения")
    ax.set_ylabel("Счёт за партию")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------- обучение
def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    models_dir = Path(args.output_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if args.load:
        agent = AfterstateAgent.load(args.load, device=args.device)
        print(f"Продолжаем с {args.load}: {agent.cfg.hidden_layers}×{agent.cfg.hidden}, "
              f"устройство {agent.device}")
        skip_pretrain = True
    else:
        cfg = AgentConfig(
            hidden=args.hidden,
            hidden_layers=args.hidden_layers,
            lr=args.lr,
            batch_size=args.batch,
            gamma=args.gamma,
            seed=args.seed,
            device=args.device,
        )
        agent = AfterstateAgent(cfg)
        skip_pretrain = args.pretrain_steps <= 0
        print(f"Новая сеть: вход {agent.state_shape}, "
              f"{cfg.hidden_layers}×{cfg.hidden}, устройство {agent.device}")

    history: list[dict] = []
    t0 = time.time()
    sup_seed = 40_000 + args.seed
    td_seed = 50_000 + args.seed
    eval_seed = 20_000 + args.seed

    # ------------------------------------------------ стадия 1: учитель
    print("Генерация демонстраций учителя...", flush=True)
    per_game = collect_supervised(args.games, sup_seed, args.max_pieces)
    if len(per_game) <= args.val_games:
        raise SystemExit("Слишком мало партий: уменьшите --val-games")
    val_games = per_game[-args.val_games:] if args.val_games else []
    train_games = per_game[:-args.val_games] if args.val_games else per_game
    train_states = np.concatenate([g[0] for g in train_games])
    train_targets = np.concatenate([g[1] for g in train_games])
    if val_games:
        val_states = np.concatenate([g[0] for g in val_games])
        val_targets = np.concatenate([g[1] for g in val_games])
    else:
        val_states, val_targets = train_states[:2000], train_targets[:2000]
    print(f"Демонстрации: {len(train_states)} обучающих и {len(val_states)} "
          f"проверочных afterstate-кадров за {time.time() - t0:.1f} c", flush=True)

    if not skip_pretrain:
        for group in agent.optimizer.param_groups:
            group["lr"] = args.pretrain_lr
        best_val = float("inf")
        for step in range(1, args.pretrain_steps + 1):
            idx = rng.integers(0, len(train_states), size=args.batch)
            x = torch.from_numpy(train_states[idx]).float().to(agent.device)
            y = torch.from_numpy(train_targets[idx]).unsqueeze(1).to(agent.device)
            pred = agent.net(x)
            loss = F.smooth_l1_loss(pred, y)
            agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.net.parameters(), 10.0)
            agent.optimizer.step()

            if step % args.log_every == 0 or step == 1:
                val_loss, val_mae, val_corr = evaluate_loss(
                    agent, val_states, val_targets)
                history.append({
                    "phase": "supervised",
                    "step": step,
                    "sup_loss": float(loss.detach().cpu()),
                    "td_loss": None,
                    "val_loss": val_loss,
                    "val_mae": val_mae,
                    "val_corr": val_corr,
                })
                print(f"[учитель] шаг {step:5d} | loss {loss.item():.4f} | "
                      f"val {val_loss:.4f} | MAE {val_mae:.3f} | "
                      f"corr {val_corr:.3f} | {time.time() - t0:.0f} c", flush=True)
                if val_loss < best_val:
                    best_val = val_loss
                    agent.save(models_dir / "pretrained_grid.pt")

        agent.save(models_dir / "pretrained_grid.pt")
        ev = evaluate(agent, args.eval_games, eval_seed, args.eval_max_pieces)
        print(f"[учитель] проверка: {format_eval(ev)}", flush=True)
        history.append({
            "phase": "supervised",
            "step": args.pretrain_steps,
            "sup_loss": None,
            "td_loss": None,
            "val_loss": None,
            "val_mae": None,
            "val_corr": None,
            "eval_lines_mean": ev["lines_mean"],
            "eval_lines_median": ev["lines_median"],
            "eval_lines_max": ev["lines_max"],
            "eval_score_mean": ev["score_mean"],
            "eval_over10": ev["over10"],
        })

    # ------------------------------------------------ стадия 2: DQfD
    if args.td_steps > 0 and args.td_games > 0:
        print("Генерация TD-переходов учителя...", flush=True)
        td_states, td_targets, td_rewards, td_next, td_dones = collect_transitions(
            args.td_games, td_seed, args.max_pieces)
        print(f"TD-переходы: {len(td_states)} за {time.time() - t0:.1f} c", flush=True)

        for group in agent.optimizer.param_groups:
            group["lr"] = args.lr
        agent.sync_target()
        best_eval = -1.0
        for step in range(1, args.td_steps + 1):
            idx = rng.integers(0, len(td_states), size=args.batch)
            x = torch.from_numpy(td_states[idx]).float().to(agent.device)
            reward = torch.from_numpy(td_rewards[idx]).unsqueeze(1).to(agent.device)
            nx = torch.from_numpy(td_next[idx]).float().to(agent.device)
            done = torch.from_numpy(td_dones[idx]).unsqueeze(1).to(agent.device)
            with torch.no_grad():
                next_q = agent.target(nx)
                td_target = reward + args.gamma * next_q * (1.0 - done)
            td_loss = F.smooth_l1_loss(agent.net(x), td_target)

            didx = rng.integers(0, len(train_states), size=args.batch)
            dx = torch.from_numpy(train_states[didx]).float().to(agent.device)
            dy = torch.from_numpy(train_targets[didx]).unsqueeze(1).to(agent.device)
            sup_loss = F.smooth_l1_loss(agent.net(dx), dy)

            loss = sup_loss + args.td_coef * td_loss
            agent.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.net.parameters(), 10.0)
            agent.optimizer.step()

            if step % args.target_sync == 0:
                agent.sync_target()

            if step % args.eval_every == 0 or step == 1:
                ev = evaluate(agent, args.eval_games, eval_seed, args.eval_max_pieces)
                print(f"[DQfD] шаг {step:5d} | TD {td_loss.item():.4f} | "
                      f"учитель {sup_loss.item():.4f} | {format_eval(ev)} | "
                      f"{time.time() - t0:.0f} c", flush=True)
                history.append({
                    "phase": "td",
                    "step": step,
                    "sup_loss": float(sup_loss.detach().cpu()),
                    "td_loss": float(td_loss.detach().cpu()),
                    "val_loss": None,
                    "val_mae": None,
                    "val_corr": None,
                    "eval_lines_mean": ev["lines_mean"],
                    "eval_lines_median": ev["lines_median"],
                    "eval_lines_max": ev["lines_max"],
                    "eval_score_mean": ev["score_mean"],
                    "eval_over10": ev["over10"],
                })
                if ev["lines_mean"] > best_eval:
                    best_eval = ev["lines_mean"]
                    agent.save(models_dir / "best_grid.pt")
                    print(f"  новый лучший результат: {best_eval:.1f} линий",
                          flush=True)

        agent.save(models_dir / "last_grid.pt")
    else:
        agent.save(models_dir / "best_grid.pt")
        agent.save(models_dir / "last_grid.pt")

    if not (models_dir / "best_grid.pt").exists():
        agent.save(models_dir / "best_grid.pt")

    # ------------------------------------------------ итоговая проверка
    if args.test_games > 0:
        print("Финальная проверка лучшей модели на независимых партиях...",
              flush=True)
        best = AfterstateAgent.load(models_dir / "best_grid.pt", device=args.device)
        test_seed = 200_000 + args.seed
        final = evaluate(best, args.test_games, test_seed, args.test_max_pieces)
        print(f"[тест] чистая сеть: {format_eval(final)}", flush=True)
        if args.shield_test:
            shield = evaluate(best, args.test_games, test_seed,
                              args.test_max_pieces, shield=True,
                              top_k=args.shield_top)
            print(f"[тест] сеть + щит: {format_eval(shield)}", flush=True)
        else:
            shield = None
        (ROOT / f"training_results_{args.run_name}.txt").write_text(
            "Финальная проверка (чистая сеть):\n"
            f"  партий: {args.test_games}\n"
            f"  линии: среднее {final['lines_mean']:.1f}, "
            f"медиана {final['lines_median']:.0f}, макс {final['lines_max']}\n"
            f"  счёт: среднее {final['score_mean']:.0f}, "
            f"медиана {final['score_median']:.0f}, макс {final['score_max']}\n"
            f"  доля 10+ линий: {final['over10']:.0f}%, "
            f"20+: {final['over20']:.0f}%, 40+: {final['over40']:.0f}%\n"
            + (f"\nС щитом top-{args.shield_top}:\n"
               f"  линии: среднее {shield['lines_mean']:.1f}, "
               f"медиана {shield['lines_median']:.0f}, макс {shield['lines_max']}\n"
               f"  счёт: среднее {shield['score_mean']:.0f}, "
               f"медиана {shield['score_median']:.0f}, макс {shield['score_max']}\n"
               f"  доля 10+ линий: {shield['over10']:.0f}%, "
               f"20+: {shield['over20']:.0f}%, 40+: {shield['over40']:.0f}%\n"
               if shield else ""),
            encoding="utf-8",
        )

    # ------------------------------------------------------------- график
    if not args.no_plot:
        save_plot(history, args.pretrain_steps,
                  ROOT / f"training_{args.run_name}.png")

    print("-" * 78)
    print(f"Готово за {time.time() - t0:.0f} c. Модели: {models_dir}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Обучение afterstate-агента в «Тетрисе»")
    p.add_argument("--games", type=int, default=70,
                   help="партий учителя для обучения с учителем")
    p.add_argument("--val-games", type=int, default=8,
                   help="сколько партий оставить для проверки")
    p.add_argument("--td-games", type=int, default=60,
                   help="партий учителя для TD-переходов")
    p.add_argument("--max-pieces", type=int, default=300,
                   help="максимум фигур в партии при сборе данных")
    p.add_argument("--pretrain-steps", type=int, default=8000)
    p.add_argument("--td-steps", type=int, default=6000)
    p.add_argument("--pretrain-lr", type=float, default=3e-4)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--td-coef", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--hidden-layers", type=int, default=3)
    p.add_argument("--target-sync", type=int, default=500)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--eval-games", type=int, default=10)
    p.add_argument("--eval-max-pieces", type=int, default=1000)
    p.add_argument("--test-games", type=int, default=60)
    p.add_argument("--test-max-pieces", type=int, default=1000)
    p.add_argument("--shield-test", action="store_true",
                   help="дополнительно проверить сеть с эвристическим щитом")
    p.add_argument("--shield-top", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="auto", help="cpu / cuda / mps / auto")
    p.add_argument("--output-dir", type=Path, default=MODELS,
                   help="куда сохранять модели")
    p.add_argument("--run-name", default="grid",
                   help="суффикс имени файла графика")
    p.add_argument("--load", type=Path, default=None,
                   help="начать с чекпоинта (стадия учителя пропускается)")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
