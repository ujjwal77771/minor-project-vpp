"""
Interactive Electro-Thermal VPP Dashboard — Streamlit
======================================================
Explore the flexibility gap in real time by adjusting electrical & thermal
asset parameters.

Launch
------
    streamlit run dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).parent))

from config import (
    VPPConfig, BatteryConfig, EVConfig, HVACConfig,
    CHPConfig, BoilerConfig, TESConfig, RenewableConfig,
)
from profiles import generate_profiles
from optimizer import run_optimisation, simulate_uncoordinated
from analysis import compute_metrics, flexibility_gap, attribute_bottlenecks

st.set_page_config(
    page_title="Electro-Thermal VPP Flexibility-Gap Explorer",
    page_icon="⚡",
    layout="wide",
)
st.title("⚡ Multi-Asset Electro-Thermal VPP — Flexibility-Gap Explorer")
st.caption(
    "BIT Mesra Minor Project | Real Ranchi Weather (Open-Meteo ERA5) + JBVNL ToD Tariff | "
    "Electrical + Thermal (CHP, Boiler, TES, HVAC) Coupling"
)

# ── Sidebar ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("📡 Data Source")
    data_source = st.radio(
        "Input profiles",
        ["official", "synthetic"],
        format_func=lambda x: "Official Ranchi Weather + JBVNL ToD" if x == "official" else "Synthetic (seed=42)",
    )

    st.header("🔧 Asset Parameters")
    st.subheader("🔋 Battery BESS")
    batt_cap  = st.slider("Capacity [kWh]",       50, 500, 200, 10)
    soc_min   = st.slider("SOC min [%]",           0,  40,  15,  5) / 100
    soc_max   = st.slider("SOC max [%]",          60, 100,  90,  5) / 100
    batt_pwr  = st.slider("Max power [kW]",       10, 150,  50,  5)
    batt_eta  = st.slider("Round-trip η [%]",     70, 100,  90,  1) / 100

    st.subheader("🔥 CHP & Thermal Storage (TES)")
    chp_pwr   = st.slider("CHP capacity [kW_e]",  20, 150,  80, 10)
    chp_ramp  = st.slider("CHP ramp rate [kW/h]",  5,  80,  20,  5)
    tes_cap   = st.slider("TES capacity [kWh_th]",50, 300, 150, 10)
    tes_loss  = st.slider("TES standby loss [%/h]",0.0, 5.0, 1.5, 0.5) / 100

    st.subheader("🚗 Electric Vehicle")
    ev_cap    = st.slider("EV battery [kWh]",     20, 100,  60,  5)
    ev_pwr    = st.slider("Charger power [kW]",    3,  22,  11,  1)
    ev_soc_req= st.slider("Departure SOC [%]",    50, 100,  80,  5) / 100

    st.subheader("❄️ HVAC")
    comfort   = st.slider("Comfort band [°C]",   1.0, 10.0, 4.0, 0.5)
    hvac_pwr  = st.slider("Max cooling [kW_th]",   5,  50,  25,  5)

    st.subheader("☀️ Renewables")
    pv_cap    = st.slider("Solar PV [kWp]",       50, 300, 150, 10)
    wind_cap  = st.slider("Wind [kW]",            20, 150,  60, 10)

eta_one = float(np.sqrt(batt_eta))
cfg = VPPConfig(
    battery=BatteryConfig(
        capacity_kwh=batt_cap, soc_min=soc_min, soc_max=soc_max,
        p_charge_max_kw=batt_pwr, p_discharge_max_kw=batt_pwr,
        eta_charge=eta_one, eta_discharge=eta_one,
    ),
    chp=CHPConfig(p_max_kw=chp_pwr, ramp_up=chp_ramp, ramp_down=chp_ramp),
    tes=TESConfig(capacity_kwh=tes_cap, standby_loss_per_h=tes_loss),
    ev=EVConfig(capacity_kwh=ev_cap, p_charge_max_kw=ev_pwr, soc_required=ev_soc_req),
    hvac=HVACConfig(q_max_kw=hvac_pwr, t_comfort_min=24 - comfort / 2, t_comfort_max=24 + comfort / 2),
    renewable=RenewableConfig(pv_capacity_kw=pv_cap, wind_capacity_kw=wind_cap),
)


@st.cache_data(show_spinner="Solving electro-thermal VPP dispatch …")
def _run(cfg_dict: dict, source: str):
    c = VPPConfig(
        battery=BatteryConfig(**cfg_dict["battery"]),
        chp=CHPConfig(**cfg_dict["chp"]),
        tes=TESConfig(**cfg_dict["tes"]),
        ev=EVConfig(**cfg_dict["ev"]),
        hvac=HVACConfig(**cfg_dict["hvac"]),
        renewable=RenewableConfig(**cfg_dict["renewable"]),
    )
    p = generate_profiles(c, seed=42, source=source)
    A = simulate_uncoordinated(c, p)
    B = run_optimisation(c, p, mode="ideal")
    C = run_optimisation(c, p, mode="constrained")
    attr = attribute_bottlenecks(B, C, c, p, run_optimisation)
    return c, p, {"A": A, "B": B, "C": C}, attr


cfg_dict = {
    "battery": cfg.battery.__dict__,
    "chp": cfg.chp.__dict__,
    "tes": cfg.tes.__dict__,
    "ev": cfg.ev.__dict__,
    "hvac": cfg.hvac.__dict__,
    "renewable": cfg.renewable.__dict__,
}

cfg_out, profiles, results, attribution = _run(cfg_dict, data_source)
met = {s: compute_metrics(results[s], profiles, cfg_out) for s in "ABC"}
fg  = flexibility_gap(results["B"], results["C"], cfg_out, profiles)

# ── Top KPI cards ────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("🎯 Flexibility Gap", f"{fg['gap_total_%']:.1f} %",
          help="Total flexibility lost due to physical constraints")
c2.metric("💰 Cost Impact (B→C)", f"₹{met['C']['total_cost_INR'] - met['B']['total_cost_INR']:+.0f}",
          delta=f"{(met['C']['total_cost_INR'] / met['B']['total_cost_INR'] - 1) * 100:+.1f}%",
          delta_color="inverse")
c3.metric("⚡ Peak Grid (C)", f"{met['C']['peak_grid_kW']:.0f} kW",
          delta=f"{met['C']['peak_grid_kW'] - met['A']['peak_grid_kW']:+.0f} vs Uncoord",
          delta_color="inverse")
c4.metric("🌱 RE Utilisation (C)", f"{met['C']['renewable_util_%']:.0f} %")

st.divider()

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Electrical Dispatch", "🔥 Thermal & TES", "🔋 SOC & EV", "🌡️ Temperature", "📈 Flexibility Gap & Bottlenecks"
])

hours = profiles["hours"]
h_state = np.arange(cfg_out.T + 1)
NAMES = {"A": "Uncoordinated", "B": "Ideal VPP", "C": "Constrained VPP"}
COLS  = {"A": "#6C757D", "B": "#00A8E8", "C": "#E63946"}

with tab1:
    fig = make_subplots(rows=1, cols=3, subplot_titles=list(NAMES.values()), shared_yaxes=True)
    for i, key in enumerate("ABC", 1):
        r = results[key]
        for name, arr, color in [
            ("Solar PV", r["p_pv"], "#F4A300"),
            ("Wind", r["p_wind"], "#00A8E8"),
            ("CHP (e)", r["p_gen"], "#E63946"),
            ("Batt Dis", r["p_discharge"], "#B5179E"),
            ("Grid Import", np.maximum(r["p_grid"], 0), "#6C757D"),
        ]:
            fig.add_trace(go.Bar(x=hours, y=arr, name=name, marker_color=color,
                                 showlegend=(i == 1), legendgroup=name), row=1, col=i)
        fig.add_trace(go.Scatter(x=hours, y=profiles["demand"], name="Demand",
                                 line=dict(color="black", dash="dash", width=2),
                                 showlegend=(i == 1), legendgroup="Demand"), row=1, col=i)
    fig.update_layout(barmode="stack", height=420, legend=dict(orientation="h", y=-0.15))
    fig.update_yaxes(title_text="kW_e", row=1, col=1)
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    col_th, col_tes = st.columns([1.4, 1])
    with col_th:
        r_c = results["C"]
        fig_th = go.Figure()
        for name, arr, col in [
            ("CHP Heat", r_c["q_chp"], "#E63946"),
            ("Gas Boiler", r_c["q_boiler"], "#F4A300"),
            ("TES Discharge", r_c["q_tes_dis"], "#7209B7"),
        ]:
            fig_th.add_trace(go.Bar(x=hours, y=arr, name=name, marker_color=col))
        fig_th.add_trace(go.Scatter(x=hours, y=profiles["thermal_demand"], name="Thermal Demand",
                                    line=dict(color="black", dash="dash", width=2)))
        fig_th.update_layout(barmode="stack", title="Scenario C: Thermal Dispatch",
                             yaxis_title="kW_th", xaxis_title="Hour", height=380)
        st.plotly_chart(fig_th, use_container_width=True)
    with col_tes:
        fig_ts = go.Figure()
        for key in "ABC":
            fig_ts.add_trace(go.Scatter(x=h_state, y=results[key]["soc_tes"] * 100,
                                        name=NAMES[key], line=dict(color=COLS[key], width=2)))
        fig_ts.update_layout(title="Thermal Energy Storage (TES) SOC",
                             yaxis_title="%", xaxis_title="Hour", height=380)
        st.plotly_chart(fig_ts, use_container_width=True)

with tab3:
    col_bat, col_ev = st.columns(2)
    with col_bat:
        fig_b = go.Figure()
        for key in "ABC":
            fig_b.add_trace(go.Scatter(x=h_state, y=results[key]["soc_bat"] * 100,
                                       name=NAMES[key], line=dict(color=COLS[key], width=2)))
        fig_b.add_hrect(y0=cfg_out.battery.soc_min*100, y1=cfg_out.battery.soc_max*100,
                        fillcolor="green", opacity=0.08, line_width=0, annotation_text="Safe band")
        fig_b.update_layout(title="Battery SOC", yaxis_title="%", xaxis_title="Hour", height=380)
        st.plotly_chart(fig_b, use_container_width=True)
    with col_ev:
        fig_e = go.Figure()
        for key in "ABC":
            fig_e.add_trace(go.Scatter(x=h_state, y=results[key]["soc_ev"] * 100,
                                       name=NAMES[key], line=dict(color=COLS[key], width=2)))
        fig_e.add_hline(y=cfg_out.ev.soc_required*100, line_dash="dot", line_color="red",
                        annotation_text="Required SOC")
        fig_e.update_layout(title="EV SOC", yaxis_title="%", xaxis_title="Hour", height=380)
        st.plotly_chart(fig_e, use_container_width=True)

with tab4:
    fig_t = go.Figure()
    fig_t.add_hrect(y0=cfg_out.hvac.t_comfort_min, y1=cfg_out.hvac.t_comfort_max,
                    fillcolor="green", opacity=0.1, annotation_text="Comfort band")
    fig_t.add_trace(go.Scatter(x=hours, y=profiles["t_outdoor"][:cfg_out.T],
                               name="Outdoor (Ranchi)", line=dict(color="gray", dash="dash")))
    for key in "ABC":
        fig_t.add_trace(go.Scatter(x=h_state, y=results[key]["t_indoor"],
                                   name=NAMES[key], line=dict(color=COLS[key], width=2)))
    fig_t.update_layout(title="Indoor Temperature", yaxis_title="°C", xaxis_title="Hour", height=400)
    st.plotly_chart(fig_t, use_container_width=True)

with tab5:
    col_ts, col_attr = st.columns([1.6, 1])
    with col_ts:
        fig_fg = go.Figure()
        fig_fg.add_trace(go.Scatter(x=hours, y=fg["flex_up_ideal"], fill="tozeroy",
                                    name="Ideal ↑", line=dict(color="#00A8E8"), opacity=0.4))
        fig_fg.add_trace(go.Scatter(x=hours, y=fg["flex_up_constrained"], fill="tozeroy",
                                    name="Constrained ↑", line=dict(color="#E63946"), opacity=0.6))
        fig_fg.add_trace(go.Scatter(x=hours, y=-fg["flex_down_ideal"], fill="tozeroy",
                                    name="Ideal ↓", line=dict(color="#00A8E8", dash="dash"), opacity=0.4))
        fig_fg.add_trace(go.Scatter(x=hours, y=-fg["flex_down_constrained"], fill="tozeroy",
                                    name="Constrained ↓", line=dict(color="#E63946", dash="dash"), opacity=0.6))
        fig_fg.update_layout(title="Hourly Flexibility Envelopes", yaxis_title="kW", xaxis_title="Hour", height=380)
        st.plotly_chart(fig_fg, use_container_width=True)
    with col_attr:
        fig_at = go.Figure(go.Bar(
            y=list(attribution.keys()),
            x=list(attribution.values()),
            orientation="h",
            marker_color=["#7209B7", "#E63946", "#2EC4B6", "#FF6B6B", "#F4A300"],
            text=[f"{v:.1f}%" for v in attribution.values()],
            textposition="outside",
        ))
        fig_at.update_layout(title="Bottleneck Attribution (%)", xaxis_title="Share of Gap [%]", height=380)
        st.plotly_chart(fig_at, use_container_width=True)

st.divider()
st.subheader("📋 Full Metrics Comparison")
df = pd.DataFrame(met).T
df.index = [NAMES[k] for k in "ABC"]
st.dataframe(df.style.format(precision=1).highlight_min(axis=0, color="#d4edda")
              .highlight_max(axis=0, color="#f8d7da"),
             use_container_width=True)
