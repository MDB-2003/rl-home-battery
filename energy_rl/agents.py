"""
agents.py - Controllers and the train / evaluate loops.

  IdleAgent        : no battery use (the "do nothing" reference cost).
  RuleBasedAgent   : hand-written TOU rule: charge off-peak, discharge in peak hours.
  QLearningAgent   : tabular Q-learning (the RL baseline required by the brief).
  train_q()        : epsilon-greedy training on randomly sampled training days.
  evaluate()       : greedy roll-out over EVERY day of a split -> metrics (+ trajectory).
"""
import numpy as np
import pandas as pd

from energy_rl.env import CHARGE, DISCHARGE, IDLE, PEAK_HOURS, EnergyEnv, is_off_peak


class IdleAgent:
    name = "No battery"

    def act(self, obs, greedy=True):
        return IDLE


class RuleBasedAgent:
    """Classic TOU arbitrage rule an installer would configure."""
    name = "Rule-based"

    def __init__(self, battery):
        self.bat = battery

    def act(self, obs, greedy=True):
        hour, soc = int(obs[0]), obs[1]
        if is_off_peak(hour) and soc < self.bat.soc_max - 1e-6:
            return CHARGE
        if hour in PEAK_HOURS and soc > self.bat.soc_min + 1e-6:
            return DISCHARGE
        return IDLE


class Discretizer:
    """
    Maps the continuous observation to a Q-table index (hour, soc_bin, demand_bin).
      SOC    : n_soc bins. Bin 0 = "empty" (at soc_min) and bin n_soc-1 = "full"
               (at soc_max) are dedicated bins; the n_soc-2 bins in between are
               equal-width. Without dedicated edge bins, "full" and "almost full"
               share a bin, the agent cannot tell when CHARGE is infeasible, and
               it keeps committing constraint violations (observed in testing).
      Demand : n_dem bins with quantile edges fitted on TRAINING data only.
               n_dem = 1 means the agent is blind to demand (ablation).
    """

    def __init__(self, battery, train_days, n_soc=10, n_dem=4):
        assert n_soc >= 3, "need at least empty / middle / full"
        self.bat, self.n_soc, self.n_dem = battery, n_soc, n_dem
        qs = np.linspace(0, 1, n_dem + 1)[1:-1]
        self.dem_edges = np.quantile(train_days[:, :-1], qs) if n_dem > 1 else np.array([])
        self.shape = (24, n_soc, n_dem)

    def __call__(self, obs):
        hour, soc, dem = int(obs[0]), obs[1], obs[2]
        frac = (soc - self.bat.soc_min) / (self.bat.soc_max - self.bat.soc_min)
        if frac <= 1e-6:
            s = 0
        elif frac >= 1 - 1e-6:
            s = self.n_soc - 1
        else:
            s = 1 + min(int(frac * (self.n_soc - 2)), self.n_soc - 3)
        d = int(np.searchsorted(self.dem_edges, dem))
        return hour, s, d


class QLearningAgent:
    """
    Tabular Q-learning:  Q(s,a) <- Q(s,a) + alpha * [r + gamma * max_a' Q(s',a') - Q(s,a)]
    Exploration: epsilon-greedy, epsilon decays exponentially per episode
                 (eps <- max(eps_min, eps * eps_decay)); eps_decay = 1 keeps it constant.
    Q is initialised to 0. Since every reward is negative (costs), 0 is optimistic,
    which itself pushes the agent to try untested actions.
    """
    name = "Q-learning"

    def __init__(self, disc, alpha=0.1, gamma=0.95, eps_start=1.0, eps_min=0.05,
                 eps_decay=0.998, seed=0):
        self.disc = disc
        self.alpha, self.gamma = alpha, gamma
        self.eps, self.eps_min, self.eps_decay = eps_start, eps_min, eps_decay
        self.Q = np.zeros(disc.shape + (3,))
        self.rng = np.random.default_rng(seed)

    def act(self, obs, greedy=False):
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.integers(3))
        return int(np.argmax(self.Q[self.disc(obs)]))

    def update(self, obs, a, r, next_obs, done):
        s = self.disc(obs)
        target = r if done else r + self.gamma * self.Q[self.disc(next_obs)].max()
        self.Q[s + (a,)] += self.alpha * (target - self.Q[s + (a,)])

    def end_episode(self):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)


def train_q(agent, env, episodes, rng, eval_fn=None, eval_every=None):
    """
    Train on randomly sampled training days.
    Returns per-episode training reward and (optionally) periodic greedy
    evaluations [(episode, eval_fn(agent)), ...] used for the convergence/overfitting plots.
    """
    ep_rewards, evals = np.zeros(episodes), []
    for ep in range(episodes):
        obs, total, done = env.reset(int(rng.integers(env.n_days))), 0.0, False
        while not done:
            a = agent.act(obs)
            nxt, r, done, _ = env.step(a)
            agent.update(obs, a, r, nxt, done)
            obs, total = nxt, total + r
        agent.end_episode()
        ep_rewards[ep] = total
        if eval_fn and ((ep + 1) % eval_every == 0 or ep == 0):
            evals.append((ep + 1, eval_fn(agent)))
    return ep_rewards, evals


def evaluate(agent, env: EnergyEnv, keep_trajectory=False):
    """Greedy roll-out over every day in env. Returns metrics dict (and trajectory DataFrame)."""
    rows = [] if keep_trajectory else None
    reward = cost = violations = 0.0
    daily_peaks = np.zeros(env.n_days)
    for d in range(env.n_days):
        obs, done = env.reset(d), False
        while not done:
            a = agent.act(obs, greedy=True)
            obs, r, done, info = env.step(a)
            reward += r
            cost += info["cost"]
            violations += info["violation"]
            daily_peaks[d] = max(daily_peaks[d], info["grid"])
            if keep_trajectory:
                rows.append(dict(day=d, action=a, **info))
    metrics = dict(
        reward_per_day=reward / env.n_days,
        cost_per_day=cost / env.n_days,
        mean_daily_peak_kw=daily_peaks.mean(),
        max_peak_kw=daily_peaks.max(),
        violations=int(violations),
    )
    return (metrics, pd.DataFrame(rows)) if keep_trajectory else metrics
