# RL Home-Battery Controller

This is one of my class projects: the final project for ELET 6303 Applied Neural Networks at the University of Houston (Fall 2026).

Reinforcement learning on 4 years of **real household electricity data** to control a simulated home battery under a time-of-use tariff. Tabular Q-learning and a DQN are benchmarked against the rule an installer would configure.

| Unseen test year 2009 | Cost / day | Saving vs no battery | Mean daily peak |
|---|---|---|---|
| No battery | $5.34 | – | 2.77 kW |
| Rule-based (charge off-peak, discharge at peak) | $4.50 | 15.8 % | 2.86 kW |
| Q-learning, textbook defaults | $4.82 | 9.9 % | 2.84 kW |
| **Q-learning, tuned** | **$4.41** | **17.4 %** | **2.69 kW** |
| **DQN** | **$4.34** | **18.7 %** | **2.67 kW** |

<sub>Mean over 5 seeds (3 for DQN). The agents are trained on 2007 only, tuned on 2008, and tested once on 2009 and 2010. The full table is in [`results/tables.md`](results/tables.md).</sub>

![week](figures/fig08_week_trajectory.png)

## What I learned

* **Looking ahead matters.** Power bought cheaply at night only pays off at the evening peak, so an agent that cares mostly about the next hour barely learns anything.
* **How you score the agent changes what it learns.** Rewarding savings compared with having no battery, instead of the raw bill, took broken battery limits from 176 a year to 0 in my reward test.
* **Default settings are not enough.** Textbook Q-learning saved 9.9%, less than a simple rule at 15.8%. After tuning it reached 17.4%.
* **Test on data the model has never seen.** I trained on 2007, tuned on 2008 and tested on 2009 and 2010.

## Highlights

* **Naive RL loses and understood RL wins.** Textbook Q-learning saves less than a simple rule. A controlled study of 8 parameters (180 runs) shows why: the discount factor dominates, because energy bought at 2 am only pays off 16 hours later.
* **Reward engineering.** Measuring reward *relative to the no-battery counterfactual* is a policy-invariant shift that removes demand noise. It turned 176 constraint violations per year into 0.
* **The rule makes peaks worse than no battery.** The RL agents learned to avoid stacking charging on top of night load.
* **Where RL actually helps:** almost all of the gain comes from summer, when evening load is too small to empty the battery during peak hours and the agent learns to spend the leftover charge in mid-price hours.
* **Tuning that survives contact with reality.** Combining every sweep's winner was unstable across seeds. Greedy forward selection on a risk-adjusted score (mean − sd) fixed it.
* **The curse of dimensionality, measured.** A demand-blind Q-table beat a demand-aware one. DQN removes the trade-off.

Full write-up with every figure and the discussion: **[REPORT.md](REPORT.md)**

## Quick start

```bash
pip install -r requirements.txt
python -m energy_rl.download      # UCI dataset, ~20 MB
python -m energy_rl.experiments   # all experiments, ~4 min on a laptop CPU
python -m energy_rl.plots         # figures/ + results/tables.md
python -m pytest -q               # simulator & agent tests
streamlit run app.py              # interactive demo
```

## Project layout

```
energy_rl/
  data.py         load, clean, resample to hourly, chronological train/val/test split
  env.py          simulated battery + TOU tariff driven by real demand; reward design
  agents.py       rule-based, tabular Q-learning, train / evaluate loops
  dqn.py          Deep Q-Network extension (replay buffer, target network)
  experiments.py  one-factor-at-a-time sweeps, forward-selection tuning, final comparison
  plots.py        every figure and table, from saved results only
  download.py     dataset fetcher
app.py            Streamlit dashboard: replay any week of the test years
tests/            physics, constraint and reward-invariance tests
results/          CSV logs of every run, tuned Q-table, summary.json, tables.md
figures/          all report figures
```

## Data

The data is the [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) dataset: one house in France, 2,075,259 one-minute readings from Dec 2006 to Nov 2010, licensed CC BY 4.0. Demand is real. The battery (5 kWh, ±1.5 kW, 90 % round trip) and the tariff ($0.10 / $0.18 / $0.35) are simulated.

## AI assistance

This code was written with the help of an AI coding assistant (Claude Code). The author reviewed, tested and can explain all of it. See [REPORT.md §11](REPORT.md#11-use-of-ai-tools) for details.
