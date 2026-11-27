"""Play the five-action Tetris DQN."""
from __future__ import annotations
import argparse, random
from pathlib import Path
import pygame
from tetris_ai.action_agent import ActionAgent
from tetris_ai.action_env import ActionTetrisGame
from tetris_ai.game import GameConfig
from tetris_ai.render import PieceVisual, Renderer

def main():
    p=argparse.ArgumentParser(description="Play the five-action Tetris agent")
    p.add_argument("--model",type=Path,default=Path("models/best_actions.pt"))
    p.add_argument("--speed",type=int,default=8,help="agent decisions per second")
    p.add_argument("--episodes",type=int,default=3,help="0 means infinite")
    p.add_argument("--max-pieces",type=int,default=0)
    p.add_argument("--device",default="auto")
    p.add_argument("--no-network",action="store_true")
    p.add_argument("--headless",action="store_true")
    p.add_argument("--seed",type=int,default=None)
    args=p.parse_args()
    if not args.model.exists():
        raise SystemExit(f"Модель не найдена: {args.model}. Сначала выполните python train.py")
    agent=ActionAgent.load(args.model,args.device)
    renderer=Renderer(headless=args.headless,show_network=not args.no_network,shield=False)
    clock=pygame.time.Clock()
    games=0
    best=0
    try:
        while args.episodes==0 or games<args.episodes:
            game=ActionTetrisGame(GameConfig(max_pieces=args.max_pieces),
                random.Random(args.seed+games) if args.seed is not None else random.Random())
            paused=False
            snapshot=None
            while not game.done:
                events=renderer.pump()
                if events is None: return
                for event in events:
                    if event.type==pygame.KEYDOWN:
                        if event.key==pygame.K_p: paused=not paused
                        elif event.key==pygame.K_s: args.speed= max(1,min(60,args.speed+2))
                if paused:
                    renderer.draw(game,best,"ИИ · пауза",snapshot=snapshot,paused=True)
                    clock.tick(30); continue
                state=game.encode()
                mask=game.action_mask()
                action=agent.choose_action(state,mask,0.0)
                if not args.no_network:
                    snapshot=agent.snapshot(state,mask,action)
                matrix=game.current_matrix
                piece=PieceVisual(game.current,matrix,game.x,game.y)
                ghost=PieceVisual(game.current,matrix,game.x,game.ghost_y())
                renderer.draw(game,best,f"ИИ · фигура {game.pieces+1} · действие {action}",
                              piece=piece,ghost=ghost,snapshot=snapshot)
                _,_,_,_=game.step(action)
                clock.tick(max(1,args.speed))
            games+=1
            best=max(best,game.score)
            print(f"Игра {games}: счёт {game.score}, линии {game.lines}, фигур {game.pieces}")
            renderer.draw(game,best,"ИИ",snapshot=snapshot)
            if not args.headless and not renderer.wait_click(): break
    finally:
        renderer.close()

if __name__=="__main__":
    main()
