"""
Publication-quality visualisation suite
========================================
Generates 6-panel figures suitable for a final project report and viva
presentation.  Uses a clean, modern colour palette.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import numpy as np
import matplotlib
matplotlib.use("Agg")                 # headless-safe
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator

# ── Colour palette (accessible, modern) ──────────────────────────────
C = {
    "solar":    "#F4A300",
    "wind":     "#00A8E8",
    "gen":      "#E63946",
    "batt_ch":  "#7209B7",
    "batt_dis": "#B5179E",
    "ev":       "#2EC4B6",
    "hvac":     "#FF6B6B",
    "grid":     "#6C757D",
    "demand":   "#212529",
    "ideal":    "#00A8E8",
    "const":    "#E63946",
    "uncoord":  "#6C757D",
    "comfort_band": "#F8F9FA",
}

LABEL = {
    "A": "Uncoordinated",
    "B": "Ideal VPP",
    "C": "Constrained VPP",
}


def _setup_ax(ax, xlabel="Hour of Day", ylabel="kW"):
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(True, alpha=0.25, linewidth=0.5)
    ax.tick_params(labelsize=8)


def _save(fig, out_dir: Path, name: str, dpi: int = 200):
    fig.savefig(out_dir / f"{name}.png", dpi=dpi, bbox_inches="tight",
                facecolor="white", edgecolor="none")
    plt.close(fig)
    print(f"  ✓ saved {name}.png")


# ═══════════════════════════════════════════════════════════════════════
#  1 · Power dispatch stacked-area comparison  (3 panels)
# ═══════════════════════════════════════════════════════════════════════

def plot_dispatch(results: dict, profiles: dict, out_dir: Path):
    hours = profiles["hours"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)
    fig.suptitle("Power Dispatch Comparison — 24-Hour Day-Ahead Schedule",
                 fontsize=14, fontweight="bold", y=1.02)

    for ax, (key, label) in zip(axes, [("A", "Uncoordinated"),
                                        ("B", "Ideal VPP"),
                                        ("C", "Constrained VPP")]):
        r = results[key]
        # Supply side (positive)
        ax.fill_between(hours, 0, r["p_pv"],   alpha=0.8, color=C["solar"],   label="Solar PV")
        bottom = r["p_pv"]
        ax.fill_between(hours, bottom, bottom + r["p_wind"], alpha=0.8, color=C["wind"], label="Wind")
        bottom = bottom + r["p_wind"]
        ax.fill_between(hours, bottom, bottom + r["p_gen"], alpha=0.8, color=C["gen"], label="Generator")
        bottom = bottom + r["p_gen"]
        ax.fill_between(hours, bottom, bottom + r["p_discharge"], alpha=0.8, color=C["batt_dis"], label="Batt Discharge")
        bottom = bottom + r["p_discharge"]
        grid_import = np.maximum(r["p_grid"], 0)
        ax.fill_between(hours, bottom, bottom + grid_import, alpha=0.6, color=C["grid"], label="Grid Import")

        # Demand line
        ax.plot(hours, profiles["demand"], "k--", lw=1.5, label="Demand", alpha=0.7)

        ax.set_title(f"Scenario {key}: {label}", fontsize=11, fontweight="bold")
        _setup_ax(ax)
        if key == "A":
            ax.legend(fontsize=7, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    _save(fig, out_dir, "01_dispatch_comparison")


# ═══════════════════════════════════════════════════════════════════════
#  2 · State-of-charge trajectories  (battery + EV)
# ═══════════════════════════════════════════════════════════════════════

def plot_soc(results: dict, cfg, out_dir: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Energy Storage State-of-Charge Trajectories",
                 fontsize=14, fontweight="bold", y=1.02)
    h_state = np.arange(cfg.T + 1)

    # Battery SOC
    for key, col, ls in [("A", C["uncoord"], "--"), ("B", C["ideal"], "-"), ("C", C["const"], "-")]:
        ax1.plot(h_state, results[key]["soc_bat"] * 100, color=col, ls=ls,
                 lw=2, label=LABEL[key])
    ax1.axhspan(cfg.battery.soc_min * 100, cfg.battery.soc_max * 100,
                alpha=0.10, color="green", label="SOC safe band")
    ax1.axhline(cfg.battery.soc_min * 100, color="green", ls=":", lw=1)
    ax1.axhline(cfg.battery.soc_max * 100, color="green", ls=":", lw=1)
    ax1.set_title("Battery BESS", fontsize=11, fontweight="bold")
    _setup_ax(ax1, ylabel="SOC [%]")
    ax1.set_ylim(-5, 105)
    ax1.legend(fontsize=8)

    # EV SOC
    for key, col, ls in [("A", C["uncoord"], "--"), ("B", C["ideal"], "-"), ("C", C["const"], "-")]:
        ax2.plot(h_state, results[key]["soc_ev"] * 100, color=col, ls=ls,
                 lw=2, label=LABEL[key])
    ax2.axhline(cfg.ev.soc_required * 100, color="red", ls=":", lw=1.5,
                label=f"Required SOC = {cfg.ev.soc_required*100:.0f}%")
    ax2.axvline(cfg.ev.departure_hour, color="orange", ls="--", lw=1,
                label=f"Departure h={cfg.ev.departure_hour}")
    ax2.axvline(cfg.ev.arrival_hour, color="blue", ls="--", lw=1,
                label=f"Arrival h={cfg.ev.arrival_hour}")
    ax2.set_title("Electric Vehicle", fontsize=11, fontweight="bold")
    _setup_ax(ax2, ylabel="SOC [%]")
    ax2.set_ylim(-5, 105)
    ax2.legend(fontsize=7, loc="lower right")

    fig.tight_layout()
    _save(fig, out_dir, "02_soc_trajectories")


# ═══════════════════════════════════════════════════════════════════════
#  3 · Indoor temperature & comfort band
# ═══════════════════════════════════════════════════════════════════════

def plot_temperature(results: dict, profiles: dict, cfg, out_dir: Path):
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle("Indoor Temperature & HVAC Comfort Band",
                 fontsize=14, fontweight="bold", y=1.02)
    h_state = np.arange(cfg.T + 1)

    ax.axhspan(cfg.hvac.t_comfort_min, cfg.hvac.t_comfort_max,
               alpha=0.15, color="green", label="Comfort band")
    ax.axhline(cfg.hvac.t_comfort_min, color="green", ls=":", lw=1)
    ax.axhline(cfg.hvac.t_comfort_max, color="green", ls=":", lw=1)

    ax.plot(profiles["hours"], profiles["t_outdoor"][:cfg.T], "k--", lw=1,
            alpha=0.5, label="Outdoor")

    for key, col, ls in [("A", C["uncoord"], "--"), ("B", C["ideal"], "-"), ("C", C["const"], "-")]:
        ax.plot(h_state, results[key]["t_indoor"], color=col, ls=ls, lw=2,
                label=LABEL[key])

    _setup_ax(ax, ylabel="Temperature [°C]")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save(fig, out_dir, "03_temperature")


# ═══════════════════════════════════════════════════════════════════════
#  4 · Flexibility-gap time series + aggregate bar chart
# ═══════════════════════════════════════════════════════════════════════

def plot_flexibility_gap(fg: dict, profiles: dict, out_dir: Path):
    hours = profiles["hours"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5),
                                    gridspec_kw={"width_ratios": [2.5, 1]})
    fig.suptitle("Flexibility Gap: Ideal vs. Physically Constrained VPP",
                 fontsize=14, fontweight="bold", y=1.02)

    # Time series
    ax1.fill_between(hours, fg["flex_up_ideal"], alpha=0.3, color=C["ideal"],
                     label="Ideal ↑")
    ax1.fill_between(hours, fg["flex_up_constrained"], alpha=0.5, color=C["const"],
                     label="Constrained ↑")
    ax1.fill_between(hours, -fg["flex_down_ideal"], alpha=0.3, color=C["ideal"],
                     label="Ideal ↓", hatch="//")
    ax1.fill_between(hours, -fg["flex_down_constrained"], alpha=0.5, color=C["const"],
                     label="Constrained ↓", hatch="//")
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_title("Hourly Flexibility Envelopes", fontsize=11, fontweight="bold")
    _setup_ax(ax1, ylabel="Flexibility [kW]")
    ax1.legend(fontsize=7, ncol=2)

    # Aggregate bar
    bars = [fg["gap_up_%"], fg["gap_down_%"], fg["gap_total_%"]]
    labels = ["Upward\nGap", "Downward\nGap", "Total\nGap"]
    colors = [C["ideal"], C["const"], "#6C3483"]
    bx = ax2.bar(labels, bars, color=colors, edgecolor="white", width=0.55)
    for bar, val in zip(bx, bars):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                 f"{val:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax2.set_title("Aggregate Flexibility Gap", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Gap [%]", fontsize=9)
    ax2.set_ylim(0, max(bars) * 1.3)
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    _save(fig, out_dir, "04_flexibility_gap")


# ═══════════════════════════════════════════════════════════════════════
#  5 · Radar chart — normalised metric comparison
# ═══════════════════════════════════════════════════════════════════════

def plot_radar(metrics_dict: dict, out_dir: Path):
    """metrics_dict: {"A": {...}, "B": {...}, "C": {...}}"""
    categories = ["Total Cost", "Peak Grid", "Emissions", "Batt Cycling",
                   "RE Utilisation", "Curtailment"]
    keys = ["total_cost_INR", "peak_grid_kW", "emissions_kgCO2",
            "battery_cycling_kWh", "renewable_util_%", "curtailment_kWh"]

    # Normalise to 0–1 (higher = worse, except RE util where higher = better)
    raw = {}
    for scenario in ["A", "B", "C"]:
        raw[scenario] = [metrics_dict[scenario][k] for k in keys]

    # min-max per metric
    n_metrics = len(keys)
    vals_norm = {}
    for scenario in ["A", "B", "C"]:
        vals_norm[scenario] = []
        for i in range(n_metrics):
            all_vals = [raw[s][i] for s in ["A", "B", "C"]]
            mn, mx = min(all_vals), max(all_vals)
            if mx - mn < 1e-9:
                vals_norm[scenario].append(0.5)
            else:
                v = (raw[scenario][i] - mn) / (mx - mn)
                # Invert RE util so higher = better → lower radar = better
                if keys[i] == "renewable_util_%":
                    v = 1.0 - v
                vals_norm[scenario].append(v)

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    fig.suptitle("Scenario Performance Comparison (lower = better)",
                 fontsize=13, fontweight="bold", y=1.02)

    for key, col, ls in [("A", C["uncoord"], "--"), ("B", C["ideal"], "-"), ("C", C["const"], "-")]:
        values = vals_norm[key] + vals_norm[key][:1]
        ax.plot(angles, values, color=col, ls=ls, lw=2, label=LABEL[key])
        ax.fill(angles, values, color=col, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_ylim(0, 1.1)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    fig.tight_layout()
    _save(fig, out_dir, "05_radar_comparison")


# ═══════════════════════════════════════════════════════════════════════
#  6 · Sensitivity heatmap
# ═══════════════════════════════════════════════════════════════════════

def plot_sensitivity(sweep_results: dict, out_dir: Path):
    """
    sweep_results: {param_name: {"values": [...], "gaps": [...]}, ...}
    """
    n = len(sweep_results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 4.5), sharey=True)
    if n == 1:
        axes = [axes]
    fig.suptitle("Sensitivity Analysis — Flexibility Gap vs. Key Parameters",
                 fontsize=14, fontweight="bold", y=1.04)

    colors_cycle = [C["ideal"], C["const"], C["solar"], C["wind"], "#6C3483"]

    for ax, (param, data), col in zip(axes, sweep_results.items(), colors_cycle):
        ax.plot(data["values"], data["gaps"], "o-", color=col, lw=2, markersize=6)
        ax.fill_between(data["values"], data["gaps"], alpha=0.15, color=col)
        ax.set_title(param, fontsize=11, fontweight="bold")
        _setup_ax(ax, xlabel=param, ylabel="Flexibility Gap [%]")

    axes[0].set_ylabel("Flexibility Gap [%]", fontsize=10)
    fig.tight_layout()
    _save(fig, out_dir, "06_sensitivity_analysis")


# ═══════════════════════════════════════════════════════════════════════
#  Master routine
# ═══════════════════════════════════════════════════════════════════════

def plot_thermal_and_attribution(results: dict, profiles: dict, cfg, attribution: dict, out_dir: Path):
    """Thermal subsystem dispatch + Asset-level flexibility-gap attribution."""
    hours = profiles["hours"]
    r_c = results["C"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5),
                                    gridspec_kw={"width_ratios": [1.5, 1]})
    fig.suptitle("Electro-Thermal Coupling & Physical Bottleneck Attribution",
                 fontsize=14, fontweight="bold", y=1.02)

    # Left: Thermal supply vs thermal demand (Constrained VPP)
    ax1.fill_between(hours, 0, r_c["q_chp"], alpha=0.8, color="#E63946", label="CHP Heat Recovery")
    b1 = r_c["q_chp"]
    ax1.fill_between(hours, b1, b1 + r_c["q_boiler"], alpha=0.75, color="#F4A300", label="Gas Boiler")
    b2 = b1 + r_c["q_boiler"]
    ax1.fill_between(hours, b2, b2 + r_c["q_tes_dis"], alpha=0.8, color="#7209B7", label="TES Discharge")
    ax1.plot(hours, profiles["thermal_demand"], "k--", lw=1.8, label="Thermal Demand")
    ax1.set_title("Scenario C: Thermal Dispatch (kW_th)", fontsize=11, fontweight="bold")
    _setup_ax(ax1, ylabel="Thermal Power [kW_th]")
    ax1.legend(fontsize=8, loc="upper left")

    # Right: Bottleneck attribution
    labels = list(attribution.keys())
    vals = list(attribution.values())
    colors = ["#7209B7", "#E63946", "#2EC4B6", "#FF6B6B", "#F4A300"]
    bars = ax2.barh(labels, vals, color=colors[:len(labels)], edgecolor="white")
    for bar, val in zip(bars, vals):
        ax2.text(bar.get_width() + 1.0, bar.get_y() + bar.get_height() / 2,
                 f"{val:.1f}%", va="center", fontsize=10, fontweight="bold")
    ax2.set_title("Flexibility Gap Attribution by Asset", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Share of Flexibility Gap [%]", fontsize=9)
    ax2.set_xlim(0, max(vals + [10]) * 1.25)
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    _save(fig, out_dir, "07_thermal_and_bottlenecks")


def generate_all_figures(
    results: dict,
    metrics_dict: dict,
    fg: dict,
    profiles: dict,
    cfg,
    sweep_results: dict,
    out_dir: str | Path = "output",
    attribution: dict | None = None,
):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    print("\n📊 Generating publication-quality figures …")

    plot_dispatch(results, profiles, out)
    plot_soc(results, cfg, out)
    plot_temperature(results, profiles, cfg, out)
    plot_flexibility_gap(fg, profiles, out)
    plot_radar(metrics_dict, out)
    if sweep_results:
        plot_sensitivity(sweep_results, out)
    if attribution:
        plot_thermal_and_attribution(results, profiles, cfg, attribution, out)

    print(f"\n✅ All figures saved to  {out.resolve()}\n")

