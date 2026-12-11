"""
dqn.py - Deep Q-Network extension (optional advanced method from the brief).

Why: tabular Q-learning must discretise SOC and demand, and every extra bin
multiplies the table size (see the n_dem sweep). A small neural network takes the
continuous observation directly and generalises across nearby states.

Standard DQN recipe (Mnih et al., 2015):
  * MLP Q-network: features -> 64 -> 64 -> 3 action values
  * experience replay buffer (breaks correlation between consecutive hours)
  * target network, hard-copied every `target_every` gradient steps (stabilises targets)
  * Huber loss, Adam optimiser, epsilon-greedy exploration with exponential decay
"""
import numpy as np
import torch
from torch import nn

from energy_rl.env import PRICES


def features(obs, battery, demand_scale):
    """Continuous features: one-hot hour (24), normalised SOC, scaled demand, price."""
    hour, soc, dem = int(obs[0]), obs[1], obs[2]
    x = np.zeros(27, dtype=np.float32)
    x[hour] = 1.0
    x[24] = (soc - battery.soc_min) / (battery.soc_max - battery.soc_min)
    x[25] = dem / demand_scale
    x[26] = PRICES[hour] / PRICES.max()
    return x


class DQNAgent:
    name = "DQN"

    def __init__(self, battery, demand_scale, gamma=0.99, lr=1e-3, batch=64,
                 buffer=50_000, target_every=500, eps_start=1.0, eps_min=0.05,
                 eps_decay=0.999, seed=0):
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.bat, self.scale = battery, demand_scale
        self.gamma, self.batch, self.target_every = gamma, batch, target_every
        self.eps, self.eps_min, self.eps_decay = eps_start, eps_min, eps_decay
        self.net = nn.Sequential(nn.Linear(27, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
        self.target = nn.Sequential(nn.Linear(27, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 3))
        self.target.load_state_dict(self.net.state_dict())
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        # Ring-buffer replay memory.
        self.S = np.zeros((buffer, 27), np.float32)
        self.S2 = np.zeros((buffer, 27), np.float32)
        self.A = np.zeros(buffer, np.int64)
        self.R = np.zeros(buffer, np.float32)
        self.D = np.zeros(buffer, np.float32)
        self.size = self.ptr = self.steps = 0

    def act(self, obs, greedy=False):
        if not greedy and self.rng.random() < self.eps:
            return int(self.rng.integers(3))
        with torch.no_grad():
            q = self.net(torch.from_numpy(features(obs, self.bat, self.scale)))
        return int(q.argmax())

    def update(self, obs, a, r, next_obs, done):
        i = self.ptr
        self.S[i] = features(obs, self.bat, self.scale)
        if not done:
            self.S2[i] = features(next_obs, self.bat, self.scale)
        self.A[i], self.R[i], self.D[i] = a, r, float(done)
        self.ptr = (self.ptr + 1) % len(self.A)
        self.size = min(self.size + 1, len(self.A))
        if self.size < 1000:          # warm-up: fill the buffer before learning
            return
        idx = self.rng.integers(self.size, size=self.batch)
        s, s2 = torch.from_numpy(self.S[idx]), torch.from_numpy(self.S2[idx])
        a_t, r_t, d_t = torch.from_numpy(self.A[idx]), torch.from_numpy(self.R[idx]), torch.from_numpy(self.D[idx])
        q = self.net(s).gather(1, a_t[:, None]).squeeze(1)
        with torch.no_grad():
            target = r_t + self.gamma * (1 - d_t) * self.target(s2).max(1).values
        loss = nn.functional.smooth_l1_loss(q, target)
        self.opt.zero_grad()
        loss.backward()
        self.opt.step()
        self.steps += 1
        if self.steps % self.target_every == 0:
            self.target.load_state_dict(self.net.state_dict())

    def end_episode(self):
        self.eps = max(self.eps_min, self.eps * self.eps_decay)
