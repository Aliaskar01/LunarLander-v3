"""Reproducible DQN training, held-out evaluation and baseline comparison."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.metadata
import json
import platform
import random
import time
from dataclasses import asdict
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from gymnasium.envs.box2d.lunar_lander import heuristic
from agent import AgentConfig, DQNAgent

ROOT = Path(__file__).resolve().parent
VALIDATION_SEEDS = list(range(8_000_000, 8_000_020))
TEST_SEEDS = list(range(9_000_000, 9_000_100))
TRAIN_SEEDS = [11, 22, 33]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def environment(render_mode=None):
    return gym.make('LunarLander-v3', render_mode=render_mode)


def runtime_info():
    names = ['torch', 'gymnasium', 'numpy', 'matplotlib', 'Box2D', 'pygame-ce']
    return {'python': platform.python_version(), 'platform': platform.platform(),
            'processor': platform.processor(), 'device': 'cpu', 'torch_threads': 1,
            'versions': {n: importlib.metadata.version(n) for n in names}}


def source_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(ROOT.glob('*.py')) if p.name in
            ['agent.py', 'model.py', 'array_replay.py', 'experiment.py']}


def episode(env, agent, seed, policy='dqn', frame_callback=None):
    state, _ = env.reset(seed=int(seed))
    rng = np.random.default_rng(int(seed) + 77_000_000)
    total, steps = 0., 0
    if frame_callback:
        frame_callback(env.render(), total, steps)
    while True:
        if policy == 'dqn':
            action = agent.select_action(state, training=False)
        elif policy == 'heuristic':
            action = heuristic(env.unwrapped, state)
        elif policy == 'random':
            action = int(rng.integers(4))
        else:
            raise ValueError(policy)
        state, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        steps += 1
        if frame_callback:
            frame_callback(env.render(), total, steps)
        if terminated or truncated:
            raw = env.unwrapped
            if raw.game_over:
                outcome = 'crash'
            elif abs(float(state[0])) >= 1.0:
                outcome = 'out_of_bounds'
            elif not raw.lander.awake:
                outcome = 'settled'
            else:
                outcome = 'time_limit'
            return {'environment_seed': int(seed), 'return': total, 'length': steps,
                    'return_ge_200': int(total >= 200), 'outcome': outcome,
                    'terminated': bool(terminated), 'truncated': bool(truncated)}


def evaluate(agent, seeds, policy='dqn'):
    env = environment()
    try:
        return [episode(env, agent, seed, policy) for seed in seeds]
    finally:
        env.close()


def summarize(rows):
    r = np.array([x['return'] for x in rows])
    return {'episodes': len(rows), 'mean_return': float(r.mean()),
            'std_return_across_episodes': float(r.std(ddof=1)) if len(r)>1 else 0.,
            'return_ge_200_percent': float(100*np.mean(r >= 200)),
            'mean_length': float(np.mean([x['length'] for x in rows])),
            'settled_percent': float(100*np.mean([x['outcome']=='settled' for x in rows])),
            'crash_percent': float(100*np.mean([x['outcome']=='crash' for x in rows]))}


def load_agent(path):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    agent = DQNAgent(8, 4, AgentConfig(**ck['config']), torch.device('cpu'), 0)
    agent.load(Path(path))
    return agent, ck.get('metadata', {})


def train(seed, episodes=1500, validation_every=100, output=None):
    if episodes <= 0 or validation_every <= 0 or not 0 < seed < 70:
        raise ValueError('positive episode counts and training seed in 1..69 required')
    out = Path(output) if output else ROOT/'runs'/f'seed_{seed}'
    if (out/'history.csv').exists():
        raise FileExistsError(f'{out} already contains a run. Use a new output directory.')
    out.mkdir(parents=True, exist_ok=True)
    setup(seed)
    cfg = AgentConfig()
    metadata = {'training_seed': seed, 'episodes': episodes,
                'training_environment_seeds': [seed*100_000+1, seed*100_000+episodes],
                'validation_seeds': VALIDATION_SEEDS, 'test_seeds': TEST_SEEDS,
                'validation_every': validation_every, 'agent_config': asdict(cfg),
                'selection_rule': 'highest mean return on 20 validation episodes; earliest tie',
                'runtime': runtime_info(), 'source_sha256': source_hashes()}
    write_json(out/'config.json', metadata)
    agent = DQNAgent(8, 4, cfg, torch.device('cpu'), seed)
    env = environment()
    history, validations, best, best_episode = [], [], -float('inf'), 0
    started = time.perf_counter()
    total_steps = 0
    with (out/'history.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['episode','environment_seed','return','length','epsilon','mean_loss','elapsed_seconds'])
        writer.writeheader()
        try:
            for ep in range(1, episodes+1):
                env_seed = seed*100_000+ep
                state, _ = env.reset(seed=env_seed)
                reward_sum, losses, length = 0., [], 0
                while True:
                    action = agent.select_action(state, training=True)
                    next_state, reward, terminated, truncated, _ = env.step(action)
                    # TimeLimit truncation ends the rollout, but retains bootstrapping.
                    agent.remember(state, action, reward, next_state, done=terminated)
                    loss = agent.learn()
                    if loss is not None:
                        losses.append(loss)
                        if agent.learn_steps % cfg.target_update == 0:
                            agent.update_target_network()
                    state = next_state
                    reward_sum += float(reward)
                    length += 1
                    total_steps += 1
                    if terminated or truncated:
                        break
                agent.decay_epsilon()
                row = {'episode':ep, 'environment_seed':env_seed, 'return':reward_sum,
                       'length':length, 'epsilon':agent.epsilon,
                       'mean_loss':float(np.mean(losses)) if losses else 0.,
                       'elapsed_seconds':time.perf_counter()-started}
                history.append(row)
                writer.writerow(row)
                f.flush()
                if ep % validation_every == 0 or ep == episodes:
                    val = summarize(evaluate(agent, VALIDATION_SEEDS))
                    validations.append({'episode':ep, **val})
                    write_csv(out/'validation.csv', validations)
                    if val['mean_return'] > best:
                        best, best_episode = val['mean_return'], ep
                        agent.save(out/'best_model.pth', {**metadata, 'checkpoint_episode':ep,
                                   'validation_mean':best, 'environment_steps':total_steps})
                if ep % 25 == 0 or ep == 1 or ep == episodes:
                    avg = np.mean([r['return'] for r in history[-100:]])
                    print(f'seed={seed} episode={ep}/{episodes} avg100={avg:.2f} steps={total_steps} elapsed={time.perf_counter()-started:.1f}s', flush=True)
        finally:
            env.close()
    agent.save(out/'final_model.pth', {**metadata, 'checkpoint_episode':episodes,
                                     'environment_steps':total_steps})
    write_json(out/'training_summary.json', {'training_seed':seed,
               'best_episode':best_episode, 'best_validation_mean':best,
               'environment_steps':total_steps, 'optimization_steps':agent.learn_steps,
               'elapsed_seconds':time.perf_counter()-started,
               'last100_training_mean':float(np.mean([r['return'] for r in history[-100:]]))})


def evaluate_all():
    setup(0)
    summary = []
    for seed in TRAIN_SEEDS:
        folder = ROOT/'runs'/f'seed_{seed}'
        agent, metadata = load_agent(folder/'best_model.pth')
        rows = evaluate(agent, TEST_SEEDS)
        write_csv(folder/'test_episodes.csv', rows)
        metric = {'method':'DQN', 'training_seed':seed, **summarize(rows)}
        write_json(folder/'test_summary.json', metric)
        summary.append(metric)
    baseline_rows=[]
    for policy in ['heuristic','random']:
        rows = evaluate(None, TEST_SEEDS, policy)
        write_csv(ROOT/'results'/f'{policy}_episodes.csv', rows)
        baseline_rows.append({'method':policy, 'training_seed':'not_applicable', **summarize(rows)})
    means = [x['mean_return'] for x in summary]
    aggregate = {'training_seeds':TRAIN_SEEDS, 'independent_training_runs':len(summary),
                 'test_episodes_per_model':len(TEST_SEEDS),
                 'mean_return_across_runs':float(np.mean(means)),
                 'std_of_run_mean_returns':float(np.std(means, ddof=1)),
                 'mean_return_ge_200_percent':float(np.mean([x['return_ge_200_percent'] for x in summary])),
                 'std_return_ge_200_percent':float(np.std([x['return_ge_200_percent'] for x in summary],ddof=1)),
                 'baselines':baseline_rows}
    write_csv(ROOT/'results'/'comparison.csv', summary+baseline_rows)
    write_json(ROOT/'results'/'aggregate.json', aggregate)
    print(json.dumps(aggregate, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('--seed', type=int, required=True)
    t.add_argument('--episodes', type=int, default=1500)
    t.add_argument('--validation-every', type=int, default=100)
    t.add_argument('--output', type=Path)
    sub.add_parser('evaluate')
    args = p.parse_args()
    if args.command == 'train':
        train(args.seed, args.episodes, args.validation_every, args.output)
    else:
        evaluate_all()


if __name__ == '__main__':
    main()
