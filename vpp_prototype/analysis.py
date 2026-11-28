"""
Metrics computation & flexibility-gap analysis
================================================
"""

from __future__ import annotations
import numpy as np
from config import VPPConfig


# ─── Scalar performance metrics ──────────────────────────────────────

def compute_metrics(result: dict, profiles: dict, cfg: VPPConfig) -> dict:
    """Return a flat dict of KPIs for one scenario."""
    T, dt = cfg.T, cfg.dt
    g = cfg.generator

    p_grid = result["p_grid"]
    p_gen  = result["p_gen"]
    p_pv   = result["p_pv"]
    p_wind = result["p_wind"]
    t_in   = result["t_indoor"][:T]

    grid_cost = float(np.sum(profiles["price"] * np.maximum(p_grid, 0)) * dt)
    gen_cost  = float(g.fuel_cost * np.sum(p_gen) * dt)

    re_avail = float(np.sum(profiles["pv_available"] + profiles["wind_available"]) * dt)
    re_used  = float(np.sum(p_pv + p_wind) * dt)

    return {
        "total_cost_$":          round(grid_cost + gen_cost, 2),
        "grid_cost_$":           round(grid_cost, 2),
        "gen_cost_$":            round(gen_cost, 2),
        "peak_grid_kW":          round(float(np.max(p_grid)), 1),
        "emissions_kgCO2":      round(float(g.emission_factor * np.sum(p_gen) * dt), 1),
        "battery_cycling_kWh":  round(float(np.sum(result["p_charge"] + result["p_discharge"]) * dt), 1),
        "renewable_util_%":      round(re_used / re_avail * 100 if re_avail else 0, 1),
        "curtailment_kWh":       round(re_avail - re_used, 1),
        "mean_indoor_°C":        round(float(np.mean(t_in)), 1),
        "max_indoor_°C":         round(float(np.max(t_in)), 1),
        "min_indoor_°C":         round(float(np.min(t_in)), 1),
    }


# ─── Per-time-step flexibility envelopes ─────────────────────────────

def compute_flexibility(
    result: dict,
    cfg: VPPConfig,
    profiles: dict,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return ``(flex_up, flex_down)`` arrays of length ``T``.

    *Upward flexibility*  = additional power the VPP can deliver (MW↑).
    *Downward flexibility* = additional power the VPP can absorb (MW↓).
    """
    T = cfg.T
    b, ev_c, h, g = cfg.battery, cfg.ev, cfg.hvac, cfg.generator
    up   = np.zeros(T)
    down = np.zeros(T)

    for t in range(T):
        # ── upward ───────────────────────────────────────────────────
        if mode == "ideal":
            bat_up = b.p_discharge_max_kw * 2.0 - result["p_discharge"][t]
            gen_up = g.p_max_kw * 1.5          - result["p_gen"][t]
        else:
            soc     = result["soc_bat"][t]
            bat_up  = min(b.p_discharge_max_kw,
                          (soc - b.soc_min) * b.capacity_kwh) - result["p_discharge"][t]
            gen_up  = g.p_max_kw - result["p_gen"][t]
            if t > 0:
                gen_up = min(gen_up, g.ramp_up)

        hvac_reduce = result["q_hvac"][t] / h.cop        # can shed cooling load
        ev_reduce   = result["p_ev"][t]                   # can defer EV charging

        up[t] = max(bat_up, 0) + max(gen_up, 0) + max(hvac_reduce, 0) + max(ev_reduce, 0)

        # ── downward ─────────────────────────────────────────────────
        if mode == "ideal":
            bat_dn = b.p_charge_max_kw * 2.0 - result["p_charge"][t]
            gen_dn = result["p_gen"][t]
            hvac_inc = (h.q_max_kw * 2.0 - result["q_hvac"][t]) / h.cop
        else:
            soc     = result["soc_bat"][t]
            bat_dn  = min(b.p_charge_max_kw,
                          (b.soc_max - soc) * b.capacity_kwh) - result["p_charge"][t]
            gen_dn  = result["p_gen"][t]
            if t > 0:
                gen_dn = min(gen_dn, g.ramp_down)
            hvac_inc = (h.q_max_kw - result["q_hvac"][t]) / h.cop

        down[t] = max(bat_dn, 0) + max(gen_dn, 0) + max(hvac_inc, 0)

    return up, down


def flexibility_gap(
    ideal_result: dict,
    constrained_result: dict,
    cfg: VPPConfig,
    profiles: dict,
) -> dict:
    """
    Compute the aggregate and per-time-step flexibility gap.

    Returns
    -------
    dict with keys ``gap_up_%``, ``gap_down_%``, ``gap_total_%``,
    ``flex_up_ideal``, ``flex_up_constrained``,
    ``flex_down_ideal``, ``flex_down_constrained``.
    """
    up_i, dn_i = compute_flexibility(ideal_result, cfg, profiles, "ideal")
    up_c, dn_c = compute_flexibility(constrained_result, cfg, profiles, "constrained")

    total_i = np.sum(up_i) + np.sum(dn_i)
    total_c = np.sum(up_c) + np.sum(dn_c)

    return {
        "gap_up_%":    round((np.sum(up_i) - np.sum(up_c)) / np.sum(up_i) * 100, 1) if np.sum(up_i) else 0,
        "gap_down_%":  round((np.sum(dn_i) - np.sum(dn_c)) / np.sum(dn_i) * 100, 1) if np.sum(dn_i) else 0,
        "gap_total_%": round((total_i - total_c) / total_i * 100, 1) if total_i else 0,
        "flex_up_ideal":        up_i,
        "flex_up_constrained":  up_c,
        "flex_down_ideal":      dn_i,
        "flex_down_constrained": dn_c,
    }


# ─── Sensitivity sweep ──────────────────────────────────────────────

def run_sensitivity(
    cfg: VPPConfig,
    profiles: dict,
    run_fn,
    param_name: str,
    values: list | np.ndarray,
    setter,
) -> list[float]:
    """
    Sweep ``param_name`` through ``values``, returning the flexibility-gap
    total percentage for each.

    Parameters
    ----------
    run_fn : callable(cfg, profiles, mode) → dict
    setter : callable(cfg, value) → None   — mutates ``cfg`` in place
    """
    import copy
    gaps: list[float] = []
    for v in values:
        c = copy.deepcopy(cfg)
        setter(c, v)
        ideal = run_fn(c, profiles, mode="ideal")
        const = run_fn(c, profiles, mode="constrained")
        fg = flexibility_gap(ideal, const, c, profiles)
        gaps.append(fg["gap_total_%"])
    return gaps

