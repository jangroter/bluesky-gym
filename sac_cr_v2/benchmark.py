"""Score a policy on fixed seeds in the original sector CR environment."""
import numpy as np
import torch
import bluesky as bs

import bluesky_gym.envs.common.FlightEnvelope as fe
import bluesky_gym.envs.common.functions as fn
from bluesky_zoo.sector_cr import sector_cr

SEEDS = {
    "select": range(10000, 10200),  # choosing checkpoints during training
    "check": range(20000, 20200),   # comparison after each setup
    "final": range(30000, 30200),   # final result only, use once
}
THRESHOLDS = (5.5, 5.0, 3.0)  # NM
DT = sector_cr.ACTION_FREQUENCY  # s
MAX_STEPS = 2500


class Straight:
    """Reference that never does anything."""
    def act(self, traffic):
        return np.zeros(len(traffic["lat"])), np.zeros(len(traffic["lat"]))


def get_traffic(env):
    traf = bs.traf
    limits = np.array([fe.get_limits_at_altitude(alt) for alt in traf.alt])
    target = []
    for i in range(env.num_ac):
        wpt = fn.nm_to_latlong(sector_cr.CENTER, env.wpts[i])
        target.append(bs.tools.geo.kwikqdrdist(traf.lat[i], traf.lon[i], wpt[0], wpt[1])[0])
    return dict(lat=traf.lat, lon=traf.lon, hdg=traf.hdg, target_hdg=np.array(target),
                cas=traf.cas, gs=traf.gs, alt=traf.alt, cas_min=limits[:, 0], cas_max=limits[:, 1])


def pair_distances():
    i, j = np.triu_indices(bs.traf.ntraf, 1)
    lat, lon = bs.traf.lat, bs.traf.lon
    return bs.tools.geo.kwikqdrdist(lat[i], lon[i], lat[j], lon[j])[1]


def run_episode(policy, env, seed):
    np.random.seed(seed)
    env.reset(seed=seed)
    agents = list(env.possible_agents)
    dist = [pair_distances()]
    reward = 0.
    done = False
    while not done and len(dist) <= MAX_STEPS:
        dh, dv = policy.act(get_traffic(env))
        actions = {a: np.array([h / sector_cr.D_HEADING, v / sector_cr.D_VELOCITY])
                   for a, h, v in zip(agents, dh, dv)}
        _, rewards, _, truncates, _ = env.step(actions)
        reward += np.mean(list(rewards.values()))
        done = all(truncates.values())
        dist.append(pair_distances())

    start, dist = dist[0], np.array(dist[1:])
    result = dict(seed=seed, reward=reward, steps=len(dist))
    for limit in THRESHOLDS:
        intrusion = dist < limit
        # A spawn intrusion lasts until the pair is separated for the first time
        separated = np.cumsum(~intrusion, axis=0) > 0
        spawn = intrusion & ~separated & (start < limit)
        new = intrusion & ~spawn
        late = new.any(0) & (new.argmax(0) * DT >= 60)
        tag = f"_{limit}"
        result["spawn_pairs" + tag] = int(spawn.any(0).sum())
        result["spawn_time" + tag] = float(spawn.sum() * DT)
        result["new_pairs" + tag] = int(new.any(0).sum())
        result["new_time" + tag] = float(new.sum() * DT)
        result["late_pairs" + tag] = int(late.sum())
        if limit == sector_cr.INTRUSION_DISTANCE:
            # every intruding pair costs both aircraft 1 per step, averaged over all aircraft
            result["drift_reward"] = reward + 2 * intrusion.sum() / env.num_ac
    return result


def evaluate(policy, env, seeds):
    """Returns one dict of metrics per seed and leaves the random states as they were."""
    np_state, torch_state = np.random.get_state(), torch.get_rng_state()
    try:
        return [run_episode(policy, env, seed) for seed in seeds]
    finally:
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)
