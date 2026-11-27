"""Обучение пятидействийного Tetris DQN с нуля."""
from __future__ import annotations
import argparse, random, time
from collections import deque
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from tetris_ai.action_agent import ActionAgent, AgentConfig
from tetris_ai.action_env import ActionTetrisGame
from tetris_ai.game import GameConfig

def evaluate(agent, games=3, max_pieces=200, seed=90000):
    lines=[]
    for i in range(games):
        game=ActionTetrisGame(GameConfig(max_pieces=max_pieces),random.Random(seed+i))
        while not game.done:
            state=game.encode(); mask=game.action_mask()
            action=agent.choose_action(state,mask,0.0)
            game.step(action)
        lines.append(game.lines)
    return float(np.mean(lines)), lines

def main():
    p=argparse.ArgumentParser(description="Train the five-action Tetris DQN from scratch")
    p.add_argument("--steps",type=int,default=250000,help="total agent decisions")
    p.add_argument("--capacity",type=int,default=20000,help="replay buffer capacity")
    p.add_argument("--batch",type=int,default=128)
    p.add_argument("--warmup",type=int,default=3000)
    p.add_argument("--target-sync",type=int,default=2000)
    p.add_argument("--eval-every",type=int,default=25000)
    p.add_argument("--eval-games",type=int,default=3)
    p.add_argument("--max-pieces",type=int,default=200)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--gamma",type=float,default=0.99)
    p.add_argument("--epsilon-start",type=float,default=1.0)
    p.add_argument("--epsilon-end",type=float,default=0.05)
    p.add_argument("--epsilon-decay",type=int,default=180000)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--device",default="auto")
    p.add_argument("--output-dir",type=Path,default=Path("models"))
    args=p.parse_args()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    rng=np.random.default_rng(args.seed)
    cfg=AgentConfig(lr=args.lr,gamma=args.gamma,device=args.device)
    agent=ActionAgent(cfg)
    replay=deque(maxlen=args.capacity)
    game=ActionTetrisGame(GameConfig(max_pieces=args.max_pieces),random.Random(args.seed))
    best=-1.0; started=time.time()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    print(f"Новая сеть: вход 5×20×10, Conv 16→32→32, скрытые слои 128→128→128, выход 5")
    print(f"Устройство: {agent.device}; шагов: {args.steps}")
    probe = game.encode()
    if probe.shape != (5, 20, 10) or agent.q_values(probe).shape != (1, 5):
        raise RuntimeError("Проверка архитектуры не пройдена: ожидаются вход 5×20×10 и пять выходов")
    for step in range(1,args.steps+1):
        if game.done:
            game=ActionTetrisGame(GameConfig(max_pieces=args.max_pieces),random.Random(args.seed+step))
        state=game.encode()
        mask=game.action_mask()
        progress=min(1.0,step/max(1,args.epsilon_decay))
        epsilon=args.epsilon_start+(args.epsilon_end-args.epsilon_start)*progress
        action=agent.choose_action(state,mask,epsilon,rng)
        _,reward,done,info=game.step(action)
        next_state=game.encode()
        next_mask=game.action_mask()
        replay.append((state.astype(np.float16),action,reward,next_state.astype(np.float16),done,next_mask))
        if len(replay)>=args.warmup:
            batch=random.sample(replay,args.batch)
            states,actions,rewards,next_states,dones,next_masks=zip(*batch)
            s=torch.as_tensor(np.stack(states),dtype=torch.float32,device=agent.device)
            a=torch.as_tensor(actions,dtype=torch.long,device=agent.device).unsqueeze(1)
            r=torch.as_tensor(rewards,dtype=torch.float32,device=agent.device).unsqueeze(1)
            ns=torch.as_tensor(np.stack(next_states),dtype=torch.float32,device=agent.device)
            d=torch.as_tensor(dones,dtype=torch.float32,device=agent.device).unsqueeze(1)
            nm=torch.as_tensor(np.stack(next_masks),dtype=torch.bool,device=agent.device)
            q=agent.net(s).gather(1,a)
            with torch.no_grad():
                nq=agent.target(ns).masked_fill(~nm,-1e9).max(dim=1,keepdim=True).values
                target=r+args.gamma*nq*(1.0-d)
            loss=F.smooth_l1_loss(q,target)
            agent.optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.net.parameters(),10.0)
            agent.optimizer.step()
        else:
            loss=None
        if step%args.target_sync==0:
            agent.sync_target()
        if step%1000==0 or step==1:
            lv=f"{loss.item():.4f}" if loss is not None else "warming up"
            print(f"step {step}/{args.steps} | epsilon {epsilon:.3f} | loss {lv} | replay {len(replay)} | lines {game.lines} | {time.time()-started:.0f}s",flush=True)
        if step%args.eval_every==0 or step==args.steps:
            mean,values=evaluate(agent,args.eval_games,args.max_pieces,100000+step)
            print(f"Проверка: среднее {mean:.1f} линий; партии {values}",flush=True)
            agent.save(args.output_dir/"last_actions.pt")
            if mean>best:
                best=mean
                agent.save(args.output_dir/"best_actions.pt")
                print(f"Новый лучший чекпоинт: {best:.1f} линий",flush=True)
    agent.save(args.output_dir/"last_actions.pt")
    if not (args.output_dir/"best_actions.pt").exists():
        agent.save(args.output_dir/"best_actions.pt")
    print(f"Обучение завершено за {time.time()-started:.0f} с. Лучшая проверка: {best:.1f} линий")

if __name__=="__main__":
    main()
