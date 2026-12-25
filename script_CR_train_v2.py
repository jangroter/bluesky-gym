"""
Train a sector CR policy. Every run gets a new folder models/sac_cr_v2/<name>/ with:
    train_config.json, episodes.csv, updates.csv, evaluations.csv
    best/, latest/      policy folders (policy.py, config.json, actor.pt) + critic.pt

    python script_CR_train_v2.py A_seed0 --seed 0
"""
import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from bluesky_zoo import sector_cr_v0
from bluesky_zoo.sector_cr import sector_cr
from sac_cr_v2 import benchmark, policy
from sac_cr_v2.replay_buffer import ReplayBuffer
from sac_cr_v2.sac import SAC, TwinCritic

parser = argparse.ArgumentParser()
parser.add_argument("name")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--network", default="A", choices=["A", "B"], help="B adds a neighbour encoder, "
                    "closest approach features and a 'no relevant neighbour' option")
parser.add_argument("--steps", type=int, default=1_000_000)
parser.add_argument("--straight-steps", type=int, default=10_000, help="near-straight steps before learning")
parser.add_argument("--straight-std", type=float, default=0.05)
parser.add_argument("--init-alpha", type=float, default=0.05)
parser.add_argument("--critic-warmup", type=int, default=0, help="first updates that only train the critics")
parser.add_argument("--update-every", type=int, default=10)
parser.add_argument("--batch-size", type=int, default=1024)
parser.add_argument("--buffer-size", type=int, help="default: large enough to keep the whole run")
parser.add_argument("--uniform-ratio", type=float, default=1.0)
parser.add_argument("--gamma", type=float, default=0.95)
parser.add_argument("--critic-lr", type=float, default=1e-3)
parser.add_argument("--eval-every", type=int, default=1000, help="episodes")
parser.add_argument("--eval-seeds", type=int, default=200)
parser.add_argument("--threads", type=int, default=1)
args = parser.parse_args()
if args.buffer_size is None:
    # every episode uses one extra slot, and episodes last about 115 steps
    args.buffer_size = int(1.05 * args.steps) + 5000

MAX_STORED_STEPS = 500  # only the first part of long episodes is used for training
MAX_EPISODE_STEPS = 2500

run = Path(__file__).resolve().parent / "models" / "sac_cr_v2" / args.name
run.mkdir(parents=True)  # fails if the run exists, so nothing is ever overwritten
(run / "train_config.json").write_text(json.dumps(vars(args), indent=2))
shutil.copy(policy.__file__, run / "policy.py")  # the code this run started with

torch.set_num_threads(args.threads)
np.random.seed(args.seed)
torch.manual_seed(args.seed)

config = dict(name=args.name, origin=f"models/sac_cr_v2/{args.name}", num_heads=5,
              hidden_dims=[256, 256], layer_norm=False, activation="relu", max_neighbours=10,
              d_heading=sector_cr.D_HEADING, d_velocity=sector_cr.D_VELOCITY,
              center=list(sector_cr.CENTER))
if args.network == "B":
    config.update(encoder_dims=[32, 8], cpa_features=True, no_neighbour=True)

env = sector_cr_v0.SectorCR_ATT_alt(render_mode=None)
agents = list(env.possible_agents)
actor = policy.Actor(config, init_std=args.straight_std)
buffer = ReplayBuffer(11, 2, env.num_ac, args.buffer_size, args.batch_size, args.uniform_ratio)
model = SAC(actor, TwinCritic(config), buffer, gamma=args.gamma,
            critic_lr=args.critic_lr, init_alpha=args.init_alpha)


class CsvLog:
    def __init__(self, name):
        self.path = run / name

    def write(self, row):
        new = not self.path.exists()
        with open(self.path, "a", newline="") as f:
            writer = csv.DictWriter(f, row.keys())
            if new:
                writer.writeheader()
            writer.writerow(row)


def save(name):
    folder = run / name
    folder.mkdir(exist_ok=True)
    shutil.copy(run / "policy.py", folder / "policy.py")
    (folder / "config.json").write_text(json.dumps(config, indent=2))
    torch.save(actor.state_dict(), folder / "actor.pt")
    torch.save(model.critic.state_dict(), folder / "critic.pt")


def mean_std(obs):
    with torch.no_grad():
        return actor.distribution(torch.as_tensor(obs[None], dtype=torch.float32))[1].exp().mean().item()


episode_log, update_log, eval_log = CsvLog("episodes.csv"), CsvLog("updates.csv"), CsvLog("evaluations.csv")
best, steps, updates, episode, recent = -np.inf, 0, 0, 0, []
start = time.time()


def evaluate():
    global best
    seeds = list(benchmark.SEEDS["select"])[:args.eval_seeds]
    rows = benchmark.evaluate(policy.Policy(actor, config), env, seeds)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "seed"}
    eval_log.write(dict(env_steps=steps, episode=episode, hours=(time.time() - start) / 3600, **mean))
    save("latest")
    if mean["reward"] > best:
        best = mean["reward"]
        save("best")
    print(f"{args.name}: step {steps}, eval reward {mean['reward']:.3f} (best {best:.3f}), "
          f"new pairs {mean['new_pairs_5.5']:.2f}, {(time.time() - start) / 3600:.2f} h", flush=True)


while steps < args.steps:
    observations, _ = env.reset()
    obs = np.array(list(observations.values()))
    total, length, done = 0., 0, False
    while not done:
        if steps < args.straight_steps:
            action = np.clip(np.random.normal(0, args.straight_std, (env.num_ac, 2)), -1, 1)
        else:
            action = model.get_action(obs)
        observations, rewards, _, truncates, _ = env.step(dict(zip(agents, action)))
        next_obs = np.array(list(observations.values()))
        reward = np.array(list(rewards.values()))
        if length < MAX_STORED_STEPS:
            buffer.store(obs, action, reward, next_obs)
        obs = next_obs
        total += reward.mean()
        length += 1
        steps += 1
        done = all(truncates.values()) or length >= MAX_EPISODE_STEPS

        if steps >= args.straight_steps and len(buffer) > args.batch_size and steps % args.update_every == 0:
            stats = model.update(train_actor=updates >= args.critic_warmup)
            updates += 1
            recent.append(stats)
            if updates in (1, 10, 25, 50, 100) or updates % 250 == 0:
                update_log.write(dict(env_steps=steps, updates=updates, std=mean_std(obs),
                                      **{k: float(np.mean([s[k] for s in recent])) for k in stats}))
                recent = []
    buffer.end_episode()
    episode += 1
    episode_log.write(dict(env_steps=steps, episode=episode, reward=total, length=length))
    if episode % args.eval_every == 0:
        evaluate()

evaluate()
