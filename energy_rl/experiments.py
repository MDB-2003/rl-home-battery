"""
experiments.py - The full, reproducible experiment pipeline.

Run:  python -m energy_rl.experiments          (about 3-5 min on a laptop CPU)

Protocol (controlled, one-factor-at-a-time)
  1. BASELINE config = textbook Q-learning defaults (see BASE below).
  2. For each parameter in SWEEPS, change ONLY that parameter, train with 5 seeds,
     and score the greedy policy on the VALIDATION year (2008).
  3. TUNED config = best value of every tuning sweep combined, chosen on validation
     only (the test years are never used for any decision).
  4. FINAL comparison on the unseen TEST years 2009 and 2010:
     No battery vs Rule-based vs Q-learning baseline vs Q-learning tuned vs DQN.

Every evaluation uses the SAME reward weights (RewardWeights() defaults) so that runs
trained with different reward designs are scored on one common yardstick, alongside
the physical metrics (cost $, peak kW, violations) that do not depend on the reward.

Outputs: results/*.csv, results/summary.json, results/q_tuned.npy, figures/*.png
"""
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from energy_rl.agents import (Discretizer, IdleAgent, QLearningAgent, RuleBasedAgent,
                              evaluate, train_q)
from energy_rl.data import ROOT, load_splits
from energy_rl.dqn import DQNAgent
from energy_rl.env import Battery, EnergyEnv, RewardWeights

RESULTS = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]

# ---------------------------------------------------------------- configuration
BASE = dict(
    alpha=0.1,           # learning rate
    gamma=0.95,          # discount factor (textbook default -> deliberately NOT tuned)
    explore_frac=0.6,    # epsilon decays 1.0 -> eps_min over this fraction of training
    eps_const=None,      # if set: constant epsilon instead of a decay schedule
    eps_min=0.05,
    episodes=20_000,     # training days sampled (with replacement) from 2007
    n_soc=10,            # SOC bins (incl. dedicated empty / full bins)
    n_dem=4,             # demand bins (quantiles of training demand)
    capacity=5.0,        # simulated battery kWh
    w_peak=0.5,          # reward weight on kW above the peak threshold
    w_violation=0.2,     # reward penalty per infeasible action
    relative=True,       # reward measured relative to the no-battery case
)

# sweep name -> list of (label, overrides). One factor changed at a time.
SWEEPS = {
    "alpha": [(f"α={a}", dict(alpha=a)) for a in [0.01, 0.05, 0.1, 0.3, 0.5]],
    "gamma": [(f"γ={g}", dict(gamma=g)) for g in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]],
    "exploration": [("ε=0.1 constant", dict(eps_const=0.1, explore_frac=None))]
                   + [(f"decay over {int(f*100)}%", dict(explore_frac=f)) for f in [0.1, 0.3, 0.6, 0.9]],
    "episodes": [(f"{n:,} ep", dict(episodes=n)) for n in [1_000, 5_000, 20_000, 50_000]],
    "n_soc": [(f"{n} SOC bins", dict(n_soc=n)) for n in [3, 5, 10, 20]],
    "n_dem": [(f"{n} demand bins", dict(n_dem=n)) for n in [1, 2, 4, 8]],
    "reward": [("absolute cost", dict(relative=False)),
               ("no peak term", dict(w_peak=0.0)),
               ("base (w_peak=0.5)", {}),
               ("strong peak (w_peak=2)", dict(w_peak=2.0)),
               ("no violation penalty", dict(w_violation=0.0))],
    # Hardware sensitivity, NOT a tuning knob (changes the environment itself).
    "capacity": [(f"{c} kWh", dict(capacity=c)) for c in [2.5, 5.0, 10.0]],
}
TUNING_SWEEPS = ["alpha", "gamma", "exploration", "episodes", "n_soc", "n_dem", "reward"]

DQN_CFG = dict(gamma=0.99, episodes=3_000, lr=1e-3, eps_decay=0.998)

_SPLITS = None


def splits():
    global _SPLITS
    if _SPLITS is None:
        _SPLITS = load_splits()
    return _SPLITS


def battery_for(cfg):
    return Battery(capacity_kwh=cfg["capacity"])


def eval_envs(battery, names):
    S = splits()
    return {n: EnergyEnv(S[n][0], battery, RewardWeights()) for n in names}


# ---------------------------------------------------------------- single runs
def run_q(cfg, seed, eval_on=("train", "val"), keep_q=False, curve_points=20):
    """Train one tabular Q-learning agent; return metrics, learning curves (and Q-table)."""
    S = splits()
    bat = battery_for(cfg)
    train_env = EnergyEnv(S["train"][0], bat, RewardWeights(
        w_peak=cfg["w_peak"], w_violation=cfg["w_violation"], relative_to_idle=cfg["relative"]))
    envs = eval_envs(bat, eval_on)

    if cfg["eps_const"] is not None:
        eps_start, decay = cfg["eps_const"], 1.0
    else:  # exponential decay reaching eps_min after explore_frac of the episodes
        eps_start, decay = 1.0, cfg["eps_min"] ** (1.0 / (cfg["explore_frac"] * cfg["episodes"]))

    disc = Discretizer(bat, S["train"][0], cfg["n_soc"], cfg["n_dem"])
    agent = QLearningAgent(disc, cfg["alpha"], cfg["gamma"], eps_start, cfg["eps_min"], decay, seed)

    eval_time = [0.0]

    def periodic_eval(ag):  # greedy reward on train vs val year -> convergence / overfitting curves
        t = time.perf_counter()
        out = (evaluate(ag, envs["train"])["reward_per_day"], evaluate(ag, envs["val"])["reward_per_day"])
        eval_time[0] += time.perf_counter() - t
        return out

    t0 = time.perf_counter()
    ep_rewards, evals = train_q(agent, train_env, cfg["episodes"], np.random.default_rng(seed),
                                periodic_eval, max(1, cfg["episodes"] // curve_points))
    train_seconds = time.perf_counter() - t0 - eval_time[0]

    out = dict(seed=seed, train_seconds=train_seconds, n_states=int(np.prod(disc.shape)),
               visited_frac=float((agent.Q != 0).any(-1).mean()),
               curve_ep=[e for e, _ in evals], curve_train=[x[0] for _, x in evals],
               curve_val=[x[1] for _, x in evals],
               ep_rewards=_downsample(ep_rewards, 200))
    for name, env in envs.items():
        for k, v in evaluate(agent, env).items():
            out[f"{name}_{k}"] = float(v)
    if keep_q:
        out["Q"] = agent.Q
        out["dem_edges"] = disc.dem_edges
    return out


def run_dqn(seed, eval_on=("train", "val", "test_2009", "test_2010")):
    S = splits()
    bat = Battery()
    train_env = EnergyEnv(S["train"][0], bat, RewardWeights())
    envs = eval_envs(bat, eval_on)
    agent = DQNAgent(bat, demand_scale=float(np.percentile(S["train"][0], 99)),
                     gamma=DQN_CFG["gamma"], lr=DQN_CFG["lr"], eps_decay=DQN_CFG["eps_decay"], seed=seed)
    t0 = time.perf_counter()
    ep_rewards, _ = train_q(agent, train_env, DQN_CFG["episodes"], np.random.default_rng(seed))
    out = dict(seed=seed, train_seconds=time.perf_counter() - t0,
               n_params=sum(p.numel() for p in agent.net.parameters()),
               ep_rewards=_downsample(ep_rewards, 200))
    for name, env in envs.items():
        for k, v in evaluate(agent, env).items():
            out[f"{name}_{k}"] = float(v)
    return out


def load_tuned_q():
    """Rebuild the saved tuned Q-learning agent (seed 0) for plots and the demo app."""
    cfg = json.loads((RESULTS / "summary.json").read_text())["tuned"]
    bat = battery_for(cfg)
    disc = Discretizer(bat, splits()["train"][0], cfg["n_soc"], cfg["n_dem"])
    agent = QLearningAgent(disc, seed=0)
    agent.Q = np.load(RESULTS / "q_tuned.npy")
    return agent, bat, cfg


def _downsample(x, n):
    """Moving average (window = len/n) sampled at n points, for compact learning curves."""
    w = max(1, len(x) // n)
    sm = np.convolve(x, np.ones(w) / w, mode="valid")
    idx = np.linspace(0, len(sm) - 1, min(n, len(sm))).astype(int)
    return dict(ep=(idx + w).tolist(), r=sm[idx].tolist())


def _job(args):
    kind, payload = args
    return run_dqn(**payload) if kind == "dqn" else run_q(**payload)


# ---------------------------------------------------------------- pipeline
def main():
    RESULTS.mkdir(exist_ok=True)
    t_start = time.time()
    S = splits()

    # 1+2. one-factor-at-a-time sweeps (all seeds, all configs, in parallel)
    jobs, meta = [], []
    for sweep, variants in SWEEPS.items():
        for label, over in variants:
            cfg = {**BASE, **over}
            for seed in SEEDS:
                jobs.append(("q", dict(cfg=cfg, seed=seed)))
                meta.append(dict(sweep=sweep, label=label, **{k: over.get(k, BASE[k]) for k in BASE}))
    with ProcessPoolExecutor() as pool:
        runs = list(pool.map(_job, jobs))
    rows, curves = [], {}
    for m, r in zip(meta, runs):
        curves.setdefault(f"{m['sweep']}|{m['label']}", []).append(
            {k: r.pop(k) for k in ["curve_ep", "curve_train", "curve_val", "ep_rewards"]})
        rows.append({**m, **r})
    sweep_df = pd.DataFrame(rows)
    sweep_df.to_csv(RESULTS / "sweep_runs.csv", index=False)
    (RESULTS / "curves.json").write_text(json.dumps(curves))
    print(f"sweeps done: {len(runs)} runs in {time.time() - t_start:.0f}s")

    # 3. tuned config by GREEDY FORWARD SELECTION on validation.
    # Simply merging every sweep's winner failed in an earlier run: the factors interact
    # (alpha=0.5 + 5 SOC bins gave 2 of 5 seeds hundreds of violations). So we add the
    # winners one at a time, largest gain first, and keep a change only if the
    # risk-adjusted score (mean - sd over seeds) of validation reward improves.
    g = sweep_df.groupby(["sweep", "label"], sort=False)["val_reward_per_day"]
    score = g.mean() - g.std()
    base_score = score[("alpha", "α=0.1")]
    chosen = {sw: score[sw].idxmax() for sw in TUNING_SWEEPS}
    order = sorted(TUNING_SWEEPS, key=lambda sw: score[sw].max(), reverse=True)
    tuned_over, current = {}, base_score
    path = [dict(step="baseline", sweep="-", score=base_score, accepted=True)]
    for sw in order:
        over = dict(SWEEPS[sw])[chosen[sw]]
        if all(BASE[k] == v for k, v in over.items()):
            continue  # winner is already the baseline value
        cand = {**tuned_over, **over}
        with ProcessPoolExecutor() as pool:
            rs = list(pool.map(_job, [("q", dict(cfg={**BASE, **cand}, seed=s)) for s in SEEDS]))
        vals = np.array([r["val_reward_per_day"] for r in rs])
        sc = vals.mean() - vals.std(ddof=1)
        accepted = sc > current
        path.append(dict(step=f"+ {chosen[sw]}", sweep=sw, score=sc, mean=vals.mean(), sd=vals.std(ddof=1),
                         violations=np.mean([r["val_violations"] for r in rs]), accepted=accepted))
        print(path[-1])
        if accepted:
            tuned_over, current = cand, sc
    pd.DataFrame(path).to_csv(RESULTS / "tuning_path.csv", index=False)
    tuned = {**BASE, **tuned_over}
    print("tuned overrides:", tuned_over)

    # 4. final comparison on validation + unseen test years
    final_sets = ("train", "val", "test_2009", "test_2010")
    jobs = ([("q", dict(cfg=BASE, seed=s, eval_on=final_sets)) for s in SEEDS]
            + [("q", dict(cfg=tuned, seed=s, eval_on=final_sets, keep_q=(s == 0))) for s in SEEDS]
            + [("dqn", dict(seed=s)) for s in SEEDS[:3]])
    with ProcessPoolExecutor() as pool:
        final_runs = list(pool.map(_job, jobs))
    base_runs, tuned_runs, dqn_runs = final_runs[:5], final_runs[5:10], final_runs[10:]

    np.save(RESULTS / "q_tuned.npy", tuned_runs[0].pop("Q"))
    np.save(RESULTS / "q_tuned_dem_edges.npy", tuned_runs[0].pop("dem_edges"))
    curves_final = {"Q baseline": [r.pop("ep_rewards") for r in base_runs],
                    "Q tuned": [r.pop("ep_rewards") for r in tuned_runs],
                    "DQN": [r.pop("ep_rewards") for r in dqn_runs]}
    for r in base_runs + tuned_runs:  # periodic-eval curves already saved by the sweeps
        for k in ["curve_ep", "curve_train", "curve_val"]:
            r.pop(k)
    (RESULTS / "curves_final.json").write_text(json.dumps(curves_final))

    final_rows = []
    bat = Battery()
    for agent in [IdleAgent(), RuleBasedAgent(bat)]:
        row = dict(controller=agent.name, seed=0)
        for name, env in eval_envs(bat, final_sets).items():
            for k, v in evaluate(agent, env).items():
                row[f"{name}_{k}"] = float(v)
        final_rows.append(row)
    for name, rs in [("Q-learning (baseline)", base_runs), ("Q-learning (tuned)", tuned_runs), ("DQN", dqn_runs)]:
        final_rows += [dict(controller=name, **r) for r in rs]
    final_df = pd.DataFrame(final_rows)
    final_df.to_csv(RESULTS / "final_runs.csv", index=False)

    summary = dict(base=BASE, tuned=tuned, chosen=chosen, dqn=DQN_CFG, seeds=SEEDS,
                   n_days={k: len(v[0]) for k, v in S.items()},
                   runtime_seconds=round(time.time() - t_start, 1))
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(final_df.groupby("controller", sort=False)[
        ["val_cost_per_day", "test_2009_cost_per_day", "test_2010_cost_per_day",
         "test_2009_mean_daily_peak_kw", "test_2009_violations"]].mean().round(3))
    print(f"all done in {time.time() - t_start:.0f}s")


if __name__ == "__main__":
    main()
