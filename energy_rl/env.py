"""
env.py - Simulated home-battery environment driven by REAL household demand.

What is real vs simulated
  REAL      : hourly household demand (UCI dataset, see data.py).
  SIMULATED : the battery, the time-of-use tariff, and the control loop.

Episode   : one calendar day = 24 hourly steps. SOC starts at `soc_init`.
Actions   : 0 = IDLE, 1 = CHARGE at max rate, 2 = DISCHARGE at max rate.
Observation (what the controller can see at the start of hour t):
            [hour t, battery SOC (0..1), demand of the PREVIOUS hour (kW)]
            The current hour's demand is NOT visible (no perfect forecast).
Grid      : grid_import = demand + charge_energy - discharge_delivered (>= 0).
            No export: the battery can only cover the house's own load.
Reward    : -( w_cost * energy_cost
               + w_peak * max(0, grid_import - peak_kw)      # peak-demand penalty
               + w_violation * [action was infeasible] )      # e.g. charge when full
            (+ the same cost/peak terms of the no-battery case if relative_to_idle,
             i.e. the reward is "money/peak saved vs. doing nothing")
            Infeasible actions are physically blocked (battery limits are never
            exceeded) but penalised, and counted as constraint violations.
"""
from dataclasses import dataclass

import numpy as np

IDLE, CHARGE, DISCHARGE = 0, 1, 2
ACTION_NAMES = ["idle", "charge", "discharge"]

# Simulated time-of-use tariff ($/kWh), typical residential TOU structure.
OFF_PEAK, MID, PEAK = 0.10, 0.18, 0.35
PEAK_HOURS = range(17, 21)  # 17:00-20:59


def is_off_peak(hour: int) -> bool:
    return hour < 7 or hour >= 23


def price(hour: int) -> float:
    if is_off_peak(hour):
        return OFF_PEAK
    return PEAK if hour in PEAK_HOURS else MID


PRICES = np.array([price(h) for h in range(24)])


@dataclass
class Battery:
    capacity_kwh: float = 5.0   # nameplate energy
    max_rate_kw: float = 1.5    # max charge / discharge power (kWh per 1-h step)
    efficiency: float = 0.95    # one-way; round trip = 0.95^2 ~ 0.90
    soc_min: float = 0.10       # protect battery life: never below 10 %
    soc_max: float = 0.90       # ... or above 90 %
    soc_init: float = 0.50


@dataclass
class RewardWeights:
    w_cost: float = 1.0
    w_peak: float = 0.5         # $-equivalent per kW above peak_kw
    peak_kw: float = 2.5        # ~90th percentile of training-year hourly demand
    w_violation: float = 0.2
    # Subtract what the hour would have cost with NO battery. That term depends only on
    # the real load (never on the action), so the optimal policy is unchanged, but the
    # large hour-to-hour demand noise cancels out of the learning signal.
    relative_to_idle: bool = True


class EnergyEnv:
    def __init__(self, days: np.ndarray, battery: Battery = None, weights: RewardWeights = None):
        self.days = days                      # (n_days, 25), see data.daily_episodes
        self.bat = battery or Battery()
        self.w = weights or RewardWeights()
        self.n_days = len(days)

    def reset(self, day_idx: int):
        self.demand = self.days[day_idx]      # [prev-hour, h0..h23]
        self.t = 0
        self.soc = self.bat.soc_init
        return self._obs()

    def _obs(self):
        return np.array([self.t, self.soc, self.demand[self.t]])  # demand[t] is hour t-1

    def step(self, action: int):
        b, w = self.bat, self.w
        hour = self.t
        load = self.demand[self.t + 1]        # actual demand this hour (unknown to agent beforehand)
        energy = self.soc * b.capacity_kwh
        charge_in = delivered = 0.0
        violation = False

        if action == CHARGE:
            room = b.soc_max * b.capacity_kwh - energy           # energy we may still store
            stored = min(b.max_rate_kw * b.efficiency, max(room, 0.0))
            violation = room <= 1e-6
            charge_in = stored / b.efficiency                    # energy drawn from grid
            energy += stored
        elif action == DISCHARGE:
            avail = energy - b.soc_min * b.capacity_kwh          # energy above floor
            delivered = min(b.max_rate_kw, max(avail, 0.0) * b.efficiency, load)
            violation = avail <= 1e-6
            energy -= delivered / b.efficiency

        grid = load + charge_in - delivered
        cost = PRICES[hour] * grid
        peak_excess = max(0.0, grid - w.peak_kw)
        reward = -(w.w_cost * cost + w.w_peak * peak_excess + w.w_violation * violation)
        if w.relative_to_idle:
            reward += w.w_cost * PRICES[hour] * load + w.w_peak * max(0.0, load - w.peak_kw)

        self.soc = energy / b.capacity_kwh
        self.t += 1
        done = self.t == 24
        info = dict(hour=hour, load=load, grid=grid, cost=cost, price=PRICES[hour],
                    charge=charge_in, discharge=delivered, violation=violation, soc=self.soc)
        return (None if done else self._obs()), reward, done, info
