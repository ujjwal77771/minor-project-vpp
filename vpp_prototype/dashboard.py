"""
Interactive VPP Dashboard — Streamlit
======================================
Explore the flexibility gap in real time by adjusting asset parameters.

Launch
------
    streamlit run dashboard.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Ensure local imports work
sys.path.insert(0, str(Path(__file__).parent))

from config import VPPConfig, BatteryConfig, EVConfig, HVACConfig, GeneratorConfig
from profiles import generate_profiles
from optimizer import run_optimisation, simulate_uncoordinated
from analysis import compute_metrics, flexibility_gap


# ═══════════════════════════════════════════════════════════════════════
#  Page config
# ═══════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="VPP Flexibility-Gap Explorer",
    page_icon="⚡",
    layout="wide",
)
st.title("⚡ Virtual Power Plant — Flexibility-Gap Explorer")
st.caption(
    "Adjust physical asset parameters on the left and watch how the "
    "flexibility gap between ideal and constrained operation changes in real time."
)

# ═══════════════════════════════════════════════════════════════════════
#  Sidebar — parameter controls
# ═══════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("🔧 Asset Parameters")

    st.subheader("🔋 Battery BESS")
    batt_cap  = st.slider("Capacity [kWh]",       50, 600, 200, 10)
    soc_min   = st.slider("SOC min [%]",           0, 40, 10, 5) / 100
    soc_max   = st.slider("SOC max [%]",          60, 100, 90, 5) / 100
    batt_pwr  = st.slider("Max power [kW]",       10, 150, 50, 5)
    batt_eta  = st.slider("Round-trip η [%]",     70, 100, 90, 1) / 100

    st.subheader("🚗 Electric Vehicle")
    ev_cap    = st.slider("EV battery [kWh]",     20, 100, 60, 5)
    ev_pwr    = st.slider("Charger power [kW]",    3,  22, 11, 1)
    ev_soc_req= st.slider("Departure SOC [%]",    50, 100, 80, 5) / 100

    st.subheader("❄️ HVAC")
    comfort   = st.slider("Comfort band [°C]",   1.0, 10.0, 4.0, 0.5)
    hvac_pwr  = st.slider("Max cooling [kW]",      5,  50, 20, 2)
    cop       = st.slider("COP",                 2.0, 6.0, 3.5, 0.1)

    st.subheader("🏭 Generator")
    gen_pwr   = st.slider("Max output [kW]",       20, 200, 100, 10)
    ramp      = st.slider("Ramp rate [kW/h]",      5, 100,  30, 5)

    st.subheader("☀️ Renewables")
    pv_cap    = st.slider("Solar PV [kWp]",        50, 400, 150, 10)
    wind_cap  = st.slider("Wind [kW]",             20, 200,  80, 10)

    st.subheader("⚖️ Optimisation Weights")
    w_cost    = st.slider("Cost",             0.0, 2.0, 1.0, 0.1)
    w_peak    = st.slider("Peak shaving",     0.0, 2.0, 0.5, 0.1)
    w_emission= st.slider("Emissions",        0.0, 2.0, 0.3, 0.1)


# ═══════════════════════════════════════════════════════════════════════
#  Build config from sidebar values
# ═══════════════════════════════════════════════════════════════════════
eta_one = np.sqrt(batt_eta)        # symmetric split of round-trip η
cfg = VPPConfig(
    w_cost=w_cost, w_peak=w_peak, w_emission=w_emission,
    battery=BatteryConfig(
        capacity_kwh=batt_cap, soc_min=soc_min, soc_max=soc_max,
        p_charge_max_kw=batt_pwr, p_discharge_max_kw=batt_pwr,
        eta_charge=eta_one, eta_discharge=eta_one,
    ),
    ev=EVConfig(capacity_kwh=ev_cap, p_charge_max_kw=ev_pwr,
                soc_required=ev_soc_req),
    hvac=HVACConfig(
        q_max_kw=hvac_pwr, cop=cop,
        t_comfort_min=24 - comfort / 2, t_comfort_max=24 + comfort / 2,
    ),
    generator=GeneratorConfig(p_max_kw=gen_pwr, ramp_up=ramp, ramp_down=ramp),
)
cfg.renewable.pv_capacity_kw  = pv_cap
cfg.renewable.wind_capacity_kw = wind_cap

profiles = generate_profiles(cfg, seed=42)


# ═══════════════════════════════════════════════════════════════════════
#  Run optimisation (cached)
# ═══════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner="Running optimisation …")
def _run(cfg_dict: dict):
    """Cache-friendly wrapper — takes a dict so Streamlit can hash it."""
    c = VPPConfig(**{k: v for k, v in cfg_dict.items()
                     if k not in ("battery", "ev", "hvac", "generator", "renewable", "grid")})
    c.battery   = BatteryConfig(**cfg_dict["battery"])
    c.ev        = EVConfig(**cfg_dict["ev"])
    c.hvac      = HVACConfig(**cfg_dict["hvac"])
    c.generator = GeneratorConfig(**cfg_dict["generator"])

    # Rebuild renewables manually
    from config import RenewableConfig
    c.renewable = RenewableConfig(
        pv_capacity_kw=cfg_dict.get("pv_cap", 150),
        wind_capacity_kw=cfg_dict.get("wind_cap", 80),
    )

    p = generate_profiles(c, seed=42)
    A = simulate_uncoordinated(c, p)
    B = run_optimisation(c, p, mode="ideal")
    C = run_optimisation(c, p, mode="constrained")
    return c, p, {"A": A, "B": B, "C": C}


# Serialise config for caching
cfg_dict = {
    "T": cfg.T, "dt": cfg.dt,
    "w_cost": cfg.w_cost, "w_peak": cfg.w_peak,
    "w_emission": cfg.w_emission, "w_degradation": cfg.w_degradation,
    "w_curtailment": cfg.w_curtailment,
    "battery": cfg.battery.__dict__,
    "ev": cfg.ev.__dict__,
    "hvac": cfg.hvac.__dict__,
    "generator": cfg.generator.__dict__,
    "pv_cap": pv_cap, "wind_cap": wind_cap,
}

cfg_out, profiles, results = _run(cfg_dict)

# Metrics & flexibility gap
met = {s: compute_metrics(results[s], profiles, cfg_out) for s in "ABC"}
fg  = flexibility_gap(results["B"], results["C"], cfg_out, profiles)


# ═══════════════════════════════════════════════════════════════════════
#  Dashboard layout
# ═══════════════════════════════════════════════════════════════════════

# ── Top KPI cards ────────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
c1.metric("🎯 Flexibility Gap", f"{fg['gap_total_%']:.1f} %",
          help="Total flexibility lost due to physical constraints")
c2.metric("💰 Cost Savings (B→C)", f"${met['C']['total_cost_$'] - met['B']['total_cost_$']:+.1f}",
          delta=f"{(met['C']['total_cost_$'] / met['B']['total_cost_$'] - 1) * 100:+.1f}%",
          delta_color="inverse")
c3.metric("⚡ Peak Grid (C)", f"{met['C']['peak_grid_kW']:.0f} kW",
          delta=f"{met['C']['peak_grid_kW'] - met['A']['peak_grid_kW']:+.0f} vs Uncoord",
          delta_color="inverse")
c4.metric("🌱 RE Utilisation (C)", f"{met['C']['renewable_util_%']:.0f} %")

st.divider()

# ── Tabs ─────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Power Dispatch", "🔋 State of Charge", "🌡️ Temperature", "📈 Flexibility Gap"
])

hours = profiles["hours"]
h_state = np.arange(cfg_out.T + 1)
NAMES = {"A": "Uncoordinated", "B": "Ideal VPP", "C": "Constrained VPP"}
COLS  = {"A": "#6C757D", "B": "#00A8E8", "C": "#E63946"}


# ── Tab 1: Dispatch ──────────────────────────────────────────────────
with tab1:
    fig = make_subplots(rows=1, cols=3, subplot_titles=list(NAMES.values()),
                        shared_yaxes=True)
    for i, key in enumerate("ABC", 1):
        r = results[key]
        for name, arr, color in [
            ("Solar", r["p_pv"], "#F4A300"),
            ("Wind", r["p_wind"], "#00A8E8"),
            ("Generator", r["p_gen"], "#E63946"),
            ("Batt Dis", r["p_discharge"], "#B5179E"),
            ("Grid Import", np.maximum(r["p_grid"], 0), "#6C757D"),
        ]:
            fig.add_trace(go.Bar(x=hours, y=arr, name=name,
                                  marker_color=color, showlegend=(i == 1),
                                  legendgroup=name),
                          row=1, col=i)
        fig.add_trace(go.Scatter(x=hours, y=profiles["demand"], name="Demand",
                                  line=dict(color="black", dash="dash", width=2),
                                  showlegend=(i == 1), legendgroup="Demand"),
                      row=1, col=i)
    fig.update_layout(barmode="stack", height=420, margin=dict(t=50),
                      legend=dict(orientation="h", y=-0.15))
    fig.update_yaxes(title_text="kW", row=1, col=1)
    st.plotly_chart(fig, use_container_width=True)


# ── Tab 2: SOC ───────────────────────────────────────────────────────
with tab2:
    col_bat, col_ev = st.columns(2)
    with col_bat:
        fig_b = go.Figure()
        for key in "ABC":
            fig_b.add_trace(go.Scatter(
                x=h_state, y=results[key]["soc_bat"] * 100,
                name=NAMES[key], line=dict(color=COLS[key], width=2)))
        fig_b.add_hrect(y0=cfg_out.battery.soc_min*100,
                        y1=cfg_out.battery.soc_max*100,
                        fillcolor="green", opacity=0.08,
                        line_width=0, annotation_text="Safe band")
        fig_b.update_layout(title="Battery SOC", yaxis_title="%",
                            xaxis_title="Hour", height=380)
        st.plotly_chart(fig_b, use_container_width=True)

    with col_ev:
        fig_e = go.Figure()
        for key in "ABC":
            fig_e.add_trace(go.Scatter(
                x=h_state, y=results[key]["soc_ev"] * 100,
                name=NAMES[key], line=dict(color=COLS[key], width=2)))
        fig_e.add_hline(y=cfg_out.ev.soc_required*100,
                        line_dash="dot", line_color="red",
                        annotation_text="Required SOC")
        fig_e.update_layout(title="EV SOC", yaxis_title="%",
                            xaxis_title="Hour", height=380)
        st.plotly_chart(fig_e, use_container_width=True)


# ── Tab 3: Temperature ──────────────────────────────────────────────
with tab3:
    fig_t = go.Figure()
    fig_t.add_hrect(y0=cfg_out.hvac.t_comfort_min,
                    y1=cfg_out.hvac.t_comfort_max,
                    fillcolor="green", opacity=0.1,
                    annotation_text="Comfort band")
    fig_t.add_trace(go.Scatter(x=hours, y=profiles["t_outdoor"][:cfg_out.T],
                                name="Outdoor", line=dict(color="gray", dash="dash")))
    for key in "ABC":
        fig_t.add_trace(go.Scatter(
            x=h_state, y=results[key]["t_indoor"],
            name=NAMES[key], line=dict(color=COLS[key], width=2)))
    fig_t.update_layout(title="Indoor Temperature", yaxis_title="°C",
                        xaxis_title="Hour", height=400)
    st.plotly_chart(fig_t, use_container_width=True)


# ── Tab 4: Flexibility Gap ──────────────────────────────────────────
with tab4:
    col_ts, col_bar = st.columns([2.5, 1])
    with col_ts:
        fig_fg = go.Figure()
        fig_fg.add_trace(go.Scatter(
            x=hours, y=fg["flex_up_ideal"], fill="tozeroy",
            name="Ideal ↑", line=dict(color="#00A8E8"), opacity=0.4))
        fig_fg.add_trace(go.Scatter(
            x=hours, y=fg["flex_up_constrained"], fill="tozeroy",
            name="Constrained ↑", line=dict(color="#E63946"), opacity=0.6))
        fig_fg.add_trace(go.Scatter(
            x=hours, y=-fg["flex_down_ideal"], fill="tozeroy",
            name="Ideal ↓", line=dict(color="#00A8E8", dash="dash"), opacity=0.4))
        fig_fg.add_trace(go.Scatter(
            x=hours, y=-fg["flex_down_constrained"], fill="tozeroy",
            name="Constrained ↓", line=dict(color="#E63946", dash="dash"), opacity=0.6))
        fig_fg.update_layout(title="Hourly Flexibility Envelopes",
                              yaxis_title="kW", xaxis_title="Hour", height=380)
        st.plotly_chart(fig_fg, use_container_width=True)

    with col_bar:
        fig_bar = go.Figure()
        fig_bar.add_trace(go.Bar(
            x=["Upward", "Downward", "Total"],
            y=[fg["gap_up_%"], fg["gap_down_%"], fg["gap_total_%"]],
            marker_color=["#00A8E8", "#E63946", "#6C3483"],
            text=[f"{v:.1f}%" for v in [fg["gap_up_%"], fg["gap_down_%"], fg["gap_total_%"]]],
            textposition="outside",
        ))
        fig_bar.update_layout(title="Aggregate Gap",
                              yaxis_title="%", height=380)
        st.plotly_chart(fig_bar, use_container_width=True)

# ── Bottom: Metrics table ────────────────────────────────────────────
st.divider()
st.subheader("📋 Full Metrics Comparison")
import pandas as pd
df = pd.DataFrame(met).T
df.index = [NAMES[k] for k in "ABC"]
st.dataframe(df.style.format(precision=1).highlight_min(axis=0, color="#d4edda")
              .highlight_max(axis=0, color="#f8d7da"),
             use_container_width=True)

st.caption("Built for BIT Mesra Minor Project — VPP Flexibility-Gap Analysis")

