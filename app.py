"""
app.py - Live demo dashboard for the presentation.

Run:  streamlit run app.py      (after `python -m energy_rl.experiments`)

Pick any period from the validation/test years and watch the tuned Q-learning agent
and the rule-based controller operate the simulated battery on REAL demand.
"""
from datetime import timedelta

import pandas as pd
import streamlit as st

from energy_rl.agents import IdleAgent, RuleBasedAgent, evaluate
from energy_rl.data import ROOT
from energy_rl.env import ACTION_NAMES, EnergyEnv, RewardWeights
from energy_rl.experiments import RESULTS, load_tuned_q, splits

st.set_page_config(page_title="RL Home Battery", layout="wide")


@st.cache_resource
def load():
    return load_tuned_q(), splits()


(agent, bat, cfg), S = load()

st.title("Reinforcement learning for home-battery energy management")
st.caption("Real household demand (UCI dataset, Sceaux, France) · simulated 5 kWh battery and "
           "time-of-use tariff · agent trained on 2007 only")

tab_demo, tab_results = st.tabs(["Live simulation", "Experiment results"])

with tab_demo:
    c1, c2, c3 = st.columns(3)
    split = c1.selectbox("Period", ["test_2009", "test_2010", "val"],
                         format_func={"test_2009": "Test 2009 (unseen)", "test_2010": "Test 2010 (unseen)",
                                      "val": "Validation 2008"}.get)
    days, dates = S[split]
    start = c2.date_input("Start date", dates[0], min_value=dates[0], max_value=dates[-1])
    n = c3.slider("Days", 1, 14, 7)
    wanted = {start + timedelta(days=i) for i in range(n)}
    idx = [i for i, d in enumerate(dates) if d in wanted]
    if not idx:
        st.warning("No complete days in that range (sensor outage). Pick another date.")
        st.stop()
    if len(idx) < n:
        st.info(f"{n - len(idx)} day(s) skipped: missing sensor data.")

    env = EnergyEnv(days[idx], bat, RewardWeights())
    res = {}
    for name, ag in [("No battery", IdleAgent()), ("Rule-based", RuleBasedAgent(bat)), ("Q-learning", agent)]:
        res[name] = evaluate(ag, env, keep_trajectory=True)

    k = st.columns(4)
    none_cost = res["No battery"][0]["cost_per_day"] * len(idx)
    for col, name in zip(k, ["No battery", "Rule-based", "Q-learning"]):
        m = res[name][0]
        cost = m["cost_per_day"] * len(idx)
        col.metric(f"{name}: cost", f"${cost:.2f}",
                   None if name == "No battery" else f"{100 * (cost / none_cost - 1):+.1f}% vs none",
                   delta_color="inverse")
    k[3].metric("Q-learning: mean daily peak", f"{res['Q-learning'][0]['mean_daily_peak_kw']:.2f} kW",
                f"{res['Q-learning'][0]['mean_daily_peak_kw'] - res['Rule-based'][0]['mean_daily_peak_kw']:+.2f} kW vs rule",
                delta_color="inverse")

    tq, tr = res["Q-learning"][1], res["Rule-based"][1]
    ts = pd.date_range(pd.Timestamp(dates[idx[0]]), periods=len(tq), freq="h")
    st.subheader("Demand and grid import (kW)")
    st.line_chart(pd.DataFrame({"real demand": tq.load.values, "grid: Q-learning": tq.grid.values,
                                "grid: rule-based": tr.grid.values}, index=ts))
    st.subheader("Battery state of charge (%)")
    st.line_chart(pd.DataFrame({"Q-learning": 100 * tq.soc.values, "rule-based": 100 * tr.soc.values}, index=ts))
    st.subheader("Actions and tariff")
    acts = pd.DataFrame({"Q-learning action": tq.action.map(dict(enumerate(ACTION_NAMES))).values,
                         "rule action": tr.action.map(dict(enumerate(ACTION_NAMES))).values,
                         "price $/kWh": tq.price.values,
                         "demand kW": tq.load.round(2).values}, index=ts)
    st.dataframe(acts, height=260)
    st.caption(f"Constraint violations: Q-learning {res['Q-learning'][0]['violations']}, "
               f"rule-based {res['Rule-based'][0]['violations']}. Tuned config: "
               f"α={cfg['alpha']}, γ={cfg['gamma']}, {cfg['n_soc']} SOC bins, {cfg['n_dem']} demand bins, "
               f"{cfg['episodes']:,} episodes.")

with tab_results:
    tables = RESULTS / "tables.md"
    for fig in sorted((ROOT / "figures").glob("*.png")):
        st.image(str(fig), caption=fig.stem, use_container_width=True)
    if tables.exists():
        st.markdown(tables.read_text())
