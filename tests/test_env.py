"""
Sanity tests for the simulator and agents. Synthetic demand only, so they run
without downloading the dataset.   Run: python -m pytest -q
"""
import numpy as np

from energy_rl.agents import Discretizer, QLearningAgent, RuleBasedAgent, evaluate, train_q
from energy_rl.env import CHARGE, DISCHARGE, PRICES, Battery, EnergyEnv, RewardWeights

RNG = np.random.default_rng(0)
DAYS = RNG.uniform(0.2, 4.0, size=(30, 25))  # 30 synthetic days, [prev-hour, 24 hours]


def test_physics_respected_under_random_actions():
    bat = Battery()
    env = EnergyEnv(DAYS, bat)
    for d in range(len(DAYS)):
        env.reset(d)
        done = False
        while not done:
            _, _, done, info = env.step(int(RNG.integers(3)))
            assert bat.soc_min - 1e-9 <= info["soc"] <= bat.soc_max + 1e-9
            assert np.isclose(info["grid"], info["load"] + info["charge"] - info["discharge"])
            assert info["grid"] >= -1e-9                      # no export
            assert info["discharge"] <= info["load"] + 1e-9   # battery only serves the house


def test_infeasible_actions_are_blocked_and_flagged():
    bat = Battery(soc_init=0.9)
    env = EnergyEnv(DAYS, bat)
    env.reset(0)
    _, _, _, info = env.step(CHARGE)
    assert info["violation"] and info["charge"] == 0 and np.isclose(info["soc"], 0.9)
    env = EnergyEnv(DAYS, Battery(soc_init=0.1))
    env.reset(0)
    _, _, _, info = env.step(DISCHARGE)
    assert info["violation"] and info["discharge"] == 0


def test_round_trip_efficiency():
    bat = Battery(capacity_kwh=100, soc_init=0.5)  # big battery so nothing clips
    env = EnergyEnv(np.full((1, 25), 3.0), bat)
    env.reset(0)
    _, _, _, c = env.step(CHARGE)       # draws 1.5 kWh from grid, stores 1.5 * 0.95
    assert np.isclose(c["charge"], 1.5) and np.isclose(c["soc"], 0.5 + 1.5 * 0.95 / 100)
    _, _, _, d = env.step(DISCHARGE)    # delivers 1.5 kWh, removes 1.5 / 0.95 from storage
    assert np.isclose(d["discharge"], 1.5) and np.isclose(d["soc"], c["soc"] - 1.5 / 0.95 / 100)


def test_relative_reward_is_a_policy_independent_shift():
    """relative_to_idle adds the no-battery cost, which is the same for every action sequence."""
    rel, ab = (EnergyEnv(DAYS, Battery(), RewardWeights(relative_to_idle=f)) for f in (True, False))
    shifts = []
    for _ in range(5):
        actions = RNG.integers(3, size=24)
        tot = []
        for env in (rel, ab):
            env.reset(3)
            tot.append(sum(env.step(int(a))[1] for a in actions))
        shifts.append(tot[0] - tot[1])
    assert np.allclose(shifts, shifts[0])
    load = DAYS[3, 1:]
    expected = (PRICES * load).sum() + 0.5 * np.maximum(0, load - 2.5).sum()
    assert np.isclose(shifts[0], expected)


def test_discretizer_edge_bins():
    bat = Battery()
    disc = Discretizer(bat, DAYS, n_soc=10, n_dem=4)
    assert disc((5, bat.soc_min, 1.0))[1] == 0
    assert disc((5, bat.soc_max, 1.0))[1] == 9
    assert 1 <= disc((5, 0.5, 1.0))[1] <= 8
    assert disc((5, 0.5, 0.0))[2] == 0 and disc((5, 0.5, 99.0))[2] == 3


def test_rule_based_never_violates_and_beats_idle():
    bat = Battery()
    env = EnergyEnv(DAYS, bat)
    m = evaluate(RuleBasedAgent(bat), env)
    assert m["violations"] == 0
    assert m["reward_per_day"] > 0  # relative reward > 0  <=> cheaper than no battery


def test_q_learning_learns_something():
    bat = Battery()
    env = EnergyEnv(DAYS, bat)
    agent = QLearningAgent(Discretizer(bat, DAYS, 10, 1), gamma=1.0, eps_decay=0.999, seed=0)
    train_q(agent, env, 3000, np.random.default_rng(0))
    assert evaluate(agent, env)["reward_per_day"] > 0
