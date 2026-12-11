"""
plots.py - All figures and tables, built ONLY from saved results (no retraining).

Run:  python -m energy_rl.plots
Outputs: figures/*.png and results/tables.md
"""
import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from energy_rl.agents import RuleBasedAgent, evaluate  # noqa: E402
from energy_rl.data import ROOT, SPLITS, load_hourly  # noqa: E402
from energy_rl.env import ACTION_NAMES, PRICES, Battery, EnergyEnv, RewardWeights  # noqa: E402
from energy_rl.experiments import RESULTS, SWEEPS, load_tuned_q, splits  # noqa: E402

FIG = ROOT / "figures"
COLORS = {"No battery": "#8c8c8c", "Rule-based": "#e08214", "Q-learning (baseline)": "#92c5de",
          "Q-learning (tuned)": "#2166ac", "DQN": "#7b3294"}
SPLIT_LABEL = {"train": "Train 2007", "val": "Val 2008", "test_2009": "Test 2009", "test_2010": "Test 2010"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.3, "font.size": 9})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ------------------------------------------------------------------ 1. data
def fig_data():
    h = load_hourly()
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), gridspec_kw={"width_ratios": [2.2, 1.2, 1]})
    daily = h.resample("D").mean()
    ax[0].plot(daily.index, daily.values, lw=0.6, color="#333")
    for (name, (a, b)), c in zip(SPLITS.items(), ["#d1e5f0", "#fddbc7", "#d9f0d3", "#e7d4e8"]):
        ax[0].axvspan(pd.Timestamp(a), pd.Timestamp(b), color=c, alpha=0.7, label=SPLIT_LABEL[name])
    ax[0].set(title="Daily mean demand (real UCI data) and chronological splits", ylabel="kW")
    ax[0].legend(ncol=4, fontsize=7, loc="upper right")

    prof = h.groupby([h.index.year, h.index.hour]).mean().unstack(0)
    for y in [2007, 2008, 2009, 2010]:
        ax[1].plot(prof.index, prof[y], label=str(y))
    tw = ax[1].twinx()
    tw.step(range(24), PRICES, where="post", color="k", ls="--", lw=1)
    tw.set_ylabel("tariff $/kWh (dashed)")
    tw.grid(False)
    ax[1].set(title="Average daily profile vs. TOU tariff", xlabel="hour", ylabel="kW")
    ax[1].legend(fontsize=7)

    ax[2].hist(h.dropna(), bins=80, color="#4393c3")
    ax[2].axvline(RewardWeights().peak_kw, color="r", ls="--", label="peak threshold 2.5 kW")
    ax[2].set(title="Hourly demand distribution", xlabel="kW")
    ax[2].legend(fontsize=7)
    save(fig, "fig01_data_overview.png")


# ------------------------------------------------------------------ 2. sweeps
def _sweep_stats(df):
    g = df.groupby(["sweep", "label"], sort=False)
    return g.agg(val_reward=("val_reward_per_day", "mean"), val_reward_std=("val_reward_per_day", "std"),
                 val_cost=("val_cost_per_day", "mean"), val_peak=("val_mean_daily_peak_kw", "mean"),
                 val_viol=("val_violations", "mean"), train_reward=("train_reward_per_day", "mean"),
                 train_seconds=("train_seconds", "mean"), n_states=("n_states", "first"),
                 visited=("visited_frac", "mean")).reset_index()


def _reference(final):
    f = final[final.controller.isin(["No battery", "Rule-based"])].set_index("controller")
    return f


def fig_sweeps(df, curves, ref):
    st = _sweep_stats(df)
    rule_r, rule_c, rule_p = ref.loc["Rule-based", ["val_reward_per_day", "val_cost_per_day", "val_mean_daily_peak_kw"]]
    none_c, none_p = ref.loc["No battery", ["val_cost_per_day", "val_mean_daily_peak_kw"]]
    for i, sweep in enumerate(SWEEPS, start=1):
        s = st[st.sweep == sweep]
        fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
        cmap = plt.get_cmap("viridis", len(s) + 1)
        ax[0].bar(range(len(s)), s.val_reward, yerr=s.val_reward_std, capsize=3,
                  color=[cmap(j) for j in range(len(s))])
        ax[0].axhline(rule_r, color=COLORS["Rule-based"], ls="--", label=f"rule-based ({rule_r:.2f})")
        ax[0].axhline(0, color=COLORS["No battery"], lw=1, label="no battery (0)")
        ax[0].set_xticks(range(len(s)), s.label, rotation=20, ha="right")
        ax[0].set(title=f"Validation reward/day (mean ± sd, 5 seeds): {sweep}", ylabel="reward / day")
        ax[0].legend(fontsize=7)

        for j, label in enumerate(s.label):
            runs = curves[f"{sweep}|{label}"]
            ep = np.array(runs[0]["curve_ep"]) / runs[0]["curve_ep"][-1]  # normalised progress
            ax[1].plot(ep, np.mean([r["curve_val"] for r in runs], 0), color=cmap(j), label=label)
        ax[1].axhline(rule_r, color=COLORS["Rule-based"], ls="--")
        ax[1].set(title="Convergence: greedy validation reward", xlabel="fraction of training completed",
                  ylabel="reward / day")
        ax[1].legend(fontsize=7)

        ax[2].scatter(s.val_peak, s.val_cost, c=[cmap(j) for j in range(len(s))], s=60, zorder=3)
        for _, r in s.iterrows():
            ax[2].annotate(r.label, (r.val_peak, r.val_cost), fontsize=7, xytext=(4, 2), textcoords="offset points")
        ax[2].scatter([rule_p], [rule_c], marker="s", color=COLORS["Rule-based"], s=60, label="rule-based")
        ax[2].scatter([none_p], [none_c], marker="X", color=COLORS["No battery"], s=60, label="no battery")
        ax[2].set(title="Trade-off (lower-left is better)", xlabel="mean daily peak import (kW)",
                  ylabel="energy cost $/day")
        ax[2].legend(fontsize=7)
        save(fig, f"fig02_{i}_sweep_{sweep}.png")
    return st


def fig_sweep_overview(st, rule_r):
    fig, ax = plt.subplots(figsize=(9, 4.2))
    sweeps = list(SWEEPS)
    for y, sweep in enumerate(sweeps):
        s = st[st.sweep == sweep]
        ax.plot([s.val_reward.min(), s.val_reward.max()], [y, y], color="#bbb", lw=6, solid_capstyle="round")
        ax.scatter(s.val_reward, [y] * len(s), color="#2166ac", zorder=3, s=18)
        best = s.loc[s.val_reward.idxmax()]
        ax.annotate(best.label, (best.val_reward, y), xytext=(6, -3), textcoords="offset points", fontsize=7)
    base = st[(st.sweep == "alpha") & (st.label == "α=0.1")].val_reward.iloc[0]
    ax.axvline(base, color="k", ls=":", label=f"baseline ({base:.2f})")
    ax.axvline(rule_r, color=COLORS["Rule-based"], ls="--", label=f"rule-based ({rule_r:.2f})")
    ax.set_yticks(range(len(sweeps)), sweeps)
    ax.set(xlabel="validation reward / day (higher is better)",
           title="Sensitivity: range of validation reward across each one-factor sweep (best value labelled)")
    ax.legend(fontsize=8)
    save(fig, "fig03_sensitivity_overview.png")


def fig_overfitting(curves):
    picks = [("alpha|α=0.1", "Baseline (4 demand bins)"), ("n_dem|8 demand bins", "8 demand bins"),
             ("n_soc|20 SOC bins", "20 SOC bins"), ("episodes|1,000 ep", "1,000 episodes"),
             ("gamma|γ=0.0", "γ = 0 (myopic)"), ("gamma|γ=1.0", "γ = 1.0")]
    fig, ax = plt.subplots(1, len(picks), figsize=(16, 3), sharey=True)
    for a, (key, title) in zip(ax, picks):
        runs = curves[key]
        ep = runs[0]["curve_ep"]
        a.plot(ep, np.mean([r["curve_train"] for r in runs], 0), label="train 2007 (greedy)")
        a.plot(ep, np.mean([r["curve_val"] for r in runs], 0), label="val 2008 (greedy)")
        a.set(title=title, xlabel="episode")
    ax[0].set_ylabel("reward / day")
    ax[0].legend(fontsize=7)
    fig.suptitle("Train vs validation reward during training (gap = overfitting to the training year)", y=1.04)
    save(fig, "fig04_train_vs_val.png")


def fig_complexity(st):
    s = st[st.sweep.isin(["n_soc", "n_dem", "episodes"])]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for sweep, m in [("n_soc", "o"), ("n_dem", "s"), ("episodes", "^")]:
        x = s[s.sweep == sweep]
        ax[0].scatter(x.n_states, x.val_reward, marker=m, s=50, label=sweep)
        ax[1].scatter(x.train_seconds, x.val_reward, marker=m, s=50, label=sweep)
        for _, r in x.iterrows():
            ax[0].annotate(r.label, (r.n_states, r.val_reward), fontsize=6, xytext=(3, 3), textcoords="offset points")
            ax[1].annotate(r.label, (r.train_seconds, r.val_reward), fontsize=6, xytext=(3, 3), textcoords="offset points")
    ax[0].set(xscale="log", xlabel="Q-table states (24 × SOC bins × demand bins)", ylabel="val reward / day",
              title="Model complexity vs performance")
    ax[1].set(xlabel="training time (s, excluding evaluation)", ylabel="val reward / day",
              title="Training cost vs performance")
    ax[0].legend(fontsize=7)
    save(fig, "fig05_complexity.png")


def fig_tuning_path(path, rule_r):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    colors = ["#2166ac" if a else "#d6604d" for a in path.accepted]
    ax.bar(range(len(path)), path.score, color=colors)
    if "mean" in path:
        ax.errorbar(range(len(path)), path["mean"], yerr=path["sd"], fmt="o", color="k", ms=3, capsize=3,
                    label="mean ± sd over 5 seeds")
    ax.axhline(rule_r, color=COLORS["Rule-based"], ls="--", label=f"rule-based ({rule_r:.2f})")
    ax.set_xticks(range(len(path)), path.step, rotation=20, ha="right")
    ax.set(ylabel="val score = mean - sd", title="Greedy forward selection (blue = kept, red = rejected: "
                                                  "made the policy worse or less reliable)")
    ax.legend(fontsize=8)
    save(fig, "fig03b_tuning_path.png")


# ------------------------------------------------------------------ 3. final comparison
ORDER = ["No battery", "Rule-based", "Q-learning (baseline)", "Q-learning (tuned)", "DQN"]


def fig_final(final):
    sets = ["val", "test_2009", "test_2010"]
    metrics = [("cost_per_day", "Energy cost ($/day)"), ("mean_daily_peak_kw", "Mean daily peak import (kW)"),
               ("violations", "Constraint violations (count)"), ("reward_per_day", "Reward / day (common weights)")]
    fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
    w = 0.16
    for a, (m, title) in zip(ax, metrics):
        for k, c in enumerate(ORDER):
            f = final[final.controller == c]
            mean = [f[f"{s}_{m}"].mean() for s in sets]
            sd = [f[f"{s}_{m}"].std() if len(f) > 1 else 0 for s in sets]
            a.bar(np.arange(3) + (k - 2) * w, mean, w, yerr=sd, capsize=2, color=COLORS[c], label=c)
        a.set_xticks(range(3), [SPLIT_LABEL[s] for s in sets])
        a.set_title(title)
        if m == "cost_per_day":
            lo = final[[f"{s}_{m}" for s in sets]].min().min()
            a.set_ylim(lo * 0.9, None)
        if m == "mean_daily_peak_kw":
            a.set_ylim(2.4, None)
    ax[0].legend(fontsize=7)
    fig.suptitle("Final comparison on validation and UNSEEN test years (error bars = sd over seeds)", y=1.03)
    save(fig, "fig06_final_comparison.png")


def fig_learning_curves(curves_final):
    fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
    for name, a in [("Q baseline", ax[0]), ("Q tuned", ax[0]), ("DQN", ax[1])]:
        runs = curves_final[name]
        n = min(len(r["r"]) for r in runs)
        ep = runs[0]["ep"][:n]
        y = np.array([r["r"][:n] for r in runs])
        c = {"Q baseline": COLORS["Q-learning (baseline)"], "Q tuned": COLORS["Q-learning (tuned)"], "DQN": COLORS["DQN"]}[name]
        a.plot(ep, y.mean(0), color=c, label=name)
        a.fill_between(ep, y.min(0), y.max(0), color=c, alpha=0.2)
    for a, t in zip(ax, ["Tabular Q-learning", "DQN"]):
        a.set(title=f"{t}: training reward (moving avg; band = seed min/max)",
              xlabel="episode (training day)", ylabel="reward / episode")
        a.legend(fontsize=8)
    save(fig, "fig07_learning_curves.png")


def _trajectory(agent, battery, days):
    env = EnergyEnv(days, battery, RewardWeights())
    _, traj = evaluate(agent, env, keep_trajectory=True)
    return traj


def fig_trajectory():
    agent, bat, _ = load_tuned_q()
    days, dates = splits()["test_2009"]
    start = next(i for i, d in enumerate(dates) if str(d) == "2009-01-12")  # a winter Monday
    week = days[start:start + 7]
    tq, tr = _trajectory(agent, bat, week), _trajectory(RuleBasedAgent(bat), bat, week)
    t = np.arange(len(tq))
    fig, ax = plt.subplots(4, 1, figsize=(14, 8.5), sharex=True)
    ax[0].plot(t, tq.load, color="k", lw=1, label="real demand")
    ax[0].plot(t, tq.grid, color=COLORS["Q-learning (tuned)"], lw=1.2, label="grid import: Q-learning")
    ax[0].plot(t, tr.grid, color=COLORS["Rule-based"], lw=1, ls="--", label="grid import: rule-based")
    ax[0].axhline(RewardWeights().peak_kw, color="r", lw=0.8, ls=":", label="peak threshold")
    ax[0].set_ylabel("kW")
    ax[0].legend(fontsize=7, ncol=4)
    ax[1].step(t, tq.action, where="post", color=COLORS["Q-learning (tuned)"], label="Q-learning")
    ax[1].step(t, tr.action + 0.08, where="post", color=COLORS["Rule-based"], ls="--", label="rule-based")
    ax[1].set_yticks([0, 1, 2], ACTION_NAMES)
    ax[1].legend(fontsize=7)
    ax[2].plot(t, tq.soc * 100, color=COLORS["Q-learning (tuned)"], label="Q-learning")
    ax[2].plot(t, tr.soc * 100, color=COLORS["Rule-based"], ls="--", label="rule-based")
    ax[2].axhspan(bat.soc_min * 100, bat.soc_max * 100, color="g", alpha=0.06)
    ax[2].set_ylabel("SOC (%)")
    ax[2].legend(fontsize=7)
    ax[3].step(t, tq.price, where="post", color="k")
    ax[3].set(ylabel="$/kWh", xlabel="hour of week (test 2009, 12-18 Jan)")
    for a in ax:
        for d in range(1, 7):
            a.axvline(d * 24, color="#999", lw=0.5)
    fig.suptitle(f"Representative evaluation week. Week cost: Q-learning ${tq.cost.sum():.2f}, "
                 f"rule-based ${tr.cost.sum():.2f}, no battery ${(tq.load * tq.price).sum():.2f}", y=1.0)
    save(fig, "fig08_week_trajectory.png")


def fig_policy():
    agent, bat, cfg = load_tuned_q()
    Q = agent.Q
    n_dem = Q.shape[2]
    fig, ax = plt.subplots(2, n_dem, figsize=(3.2 * n_dem + 1, 6.2), squeeze=False)
    cmap = matplotlib.colors.ListedColormap(["#d9d9d9", "#4393c3", "#d6604d"])
    edges = np.r_[0, np.load(RESULTS / "q_tuned_dem_edges.npy"), np.inf]
    for d in range(n_dem):
        visited = (Q[:, :, d] != 0).any(-1)
        pol = np.where(visited, Q[:, :, d].argmax(-1), np.nan)
        ax[0, d].imshow(pol.T, origin="lower", aspect="auto", cmap=cmap, vmin=0, vmax=2)
        ax[0, d].set(title=f"greedy action | prev demand {edges[d]:.2f}-{edges[d+1]:.2f} kW",
                     xlabel="hour", ylabel="SOC bin (0=empty)")
        v = np.where(visited, Q[:, :, d].max(-1), np.nan)
        im = ax[1, d].imshow(v.T, origin="lower", aspect="auto", cmap="viridis")
        ax[1, d].set(title="max Q value (expected future savings)", xlabel="hour", ylabel="SOC bin")
        fig.colorbar(im, ax=ax[1, d], fraction=0.046)
        for a in ax[:, d]:
            a.grid(False)
    handles = [matplotlib.patches.Patch(color=cmap(i), label=n) for i, n in enumerate(ACTION_NAMES)]
    fig.legend(handles=handles, loc="upper right", ncol=3, fontsize=8)
    fig.suptitle("Learned policy of the tuned Q-learning agent (blank = state never visited)", y=1.02)
    save(fig, "fig09_policy_heatmap.png")


def fig_generalization(final):
    agent, bat, _ = load_tuned_q()
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"width_ratios": [1, 2]})
    sets = ["train", "val", "test_2009", "test_2010"]
    none = final[final.controller == "No battery"]
    for k, c in enumerate(["Rule-based", "Q-learning (baseline)", "Q-learning (tuned)", "DQN"]):
        f = final[final.controller == c]
        sav = [100 * (1 - f[f"{s}_cost_per_day"] / none[f"{s}_cost_per_day"].iloc[0]) for s in sets]
        ax[0].bar(np.arange(4) + (k - 1.5) * 0.2, [x.mean() for x in sav], 0.2,
                  yerr=[x.std() if len(x) > 1 else 0 for x in sav], capsize=2, color=COLORS[c], label=c)
    ax[0].set_xticks(range(4), [SPLIT_LABEL[s] for s in sets])
    ax[0].set(ylabel="cost saving vs no battery (%)", title="Generalisation across years", ylim=(0, 27))
    ax[0].legend(fontsize=7, ncol=2, loc="upper left")

    for c, ag in [("Rule-based", RuleBasedAgent(bat)), ("Q-learning (tuned)", agent)]:
        for s, ls in [("test_2009", "-"), ("test_2010", "--")]:
            days, dates = splits()[s]
            tr = _trajectory(ag, bat, days)
            tr["month"] = [dates[d].month for d in tr.day]
            m = tr.groupby("month").apply(lambda g: 100 * (1 - g.cost.sum() / (g.load * g.price).sum()),
                                          include_groups=False)
            ax[1].plot(m.index, m.values, ls=ls, marker="o", ms=3, color=COLORS[c], label=f"{c}, {SPLIT_LABEL[s]}")
    ax[1].set(xlabel="month", ylabel="cost saving (%)", title="Seasonal behaviour on unseen test years",
              xticks=range(1, 13))
    ax[1].legend(fontsize=7)
    save(fig, "fig10_generalization.png")


# ------------------------------------------------------------------ tables
def tables(st, final, path):
    lines = ["# Result tables (auto-generated by `python -m energy_rl.plots`)\n",
             "## Tuning path (greedy forward selection on validation 2008)\n",
             "| step | score (mean - sd) | mean | sd | violations | kept? |", "|---|---|---|---|---|---|"]
    def f(x, fmt):
        return "—" if pd.isna(x) else fmt.format(x)
    for _, r in path.iterrows():
        lines.append(f"| {r.step} | {r.score:.3f} | {f(r.get('mean'), '{:.3f}')} | {f(r.get('sd'), '{:.3f}')} | "
                     f"{f(r.get('violations'), '{:.1f}')} | {'yes' if r.accepted else 'no'} |")
    lines += ["",
              "## Parameter sweeps (validation year 2008, mean over 5 seeds)\n",
              "| sweep | setting | val reward/day | ± sd | cost $/day | mean daily peak kW | violations | train reward/day | train s | states | visited |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in st.iterrows():
        lines.append(f"| {r.sweep} | {r.label} | {r.val_reward:.3f} | {r.val_reward_std:.3f} | {r.val_cost:.3f} | "
                     f"{r.val_peak:.2f} | {r.val_viol:.1f} | {r.train_reward:.3f} | {r.train_seconds:.1f} | "
                     f"{r.n_states} | {100 * r.visited:.0f}% |")
    lines += ["\n## Final comparison (mean ± sd over seeds)\n",
              "| controller | split | cost $/day | saving vs none | mean daily peak kW | max peak kW | violations | reward/day |",
              "|---|---|---|---|---|---|---|---|"]
    none = final[final.controller == "No battery"]
    for s in ["train", "val", "test_2009", "test_2010"]:
        base_cost = none[f"{s}_cost_per_day"].iloc[0]
        for c in ORDER:
            f = final[final.controller == c]

            def ms(col, fmt="{:.3f}"):
                x = f[f"{s}_{col}"]
                return fmt.format(x.mean()) + (f" ± {fmt.format(x.std())}" if len(x) > 1 else "")
            sav = 100 * (1 - f[f"{s}_cost_per_day"].mean() / base_cost)
            lines.append(f"| {c} | {SPLIT_LABEL[s]} | {ms('cost_per_day')} | {sav:.1f}% | "
                         f"{ms('mean_daily_peak_kw', '{:.2f}')} | {ms('max_peak_kw', '{:.2f}')} | "
                         f"{ms('violations', '{:.1f}')} | {ms('reward_per_day')} |")
    (RESULTS / "tables.md").write_text("\n".join(lines) + "\n")
    print("saved results/tables.md")


def main():
    FIG.mkdir(exist_ok=True)
    sweep_df = pd.read_csv(RESULTS / "sweep_runs.csv")
    final = pd.read_csv(RESULTS / "final_runs.csv")
    curves = json.loads((RESULTS / "curves.json").read_text())
    curves_final = json.loads((RESULTS / "curves_final.json").read_text())
    ref = _reference(final)
    fig_data()
    st = fig_sweeps(sweep_df, curves, ref)
    fig_sweep_overview(st, ref.loc["Rule-based", "val_reward_per_day"])
    path = pd.read_csv(RESULTS / "tuning_path.csv")
    fig_tuning_path(path, ref.loc["Rule-based", "val_reward_per_day"])
    fig_overfitting(curves)
    fig_complexity(st)
    fig_final(final)
    fig_learning_curves(curves_final)
    fig_trajectory()
    fig_policy()
    fig_generalization(final)
    tables(st, final, path)


if __name__ == "__main__":
    main()
