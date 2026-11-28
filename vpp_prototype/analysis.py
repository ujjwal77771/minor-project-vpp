"""
Metrics computation, flexibility-gap analysis & bottleneck attribution
=======================================================================
"""

from __future__ import annotations
import numpy as np
from config import VPPConfig


def compute_metrics(result: dict, profiles: dict, cfg: VPPConfig) -> dict:
    """Return a flat dict of electrical, thermal & economic KPIs for one scenario."""
    T, dt = cfg.T, cfg.dt
    chp, blr = cfg.chp, cfg.boiler

    p_grid = result["p_grid"]
    p_chp  = result["p_gen"]
    q_blr  = result["q_boiler"]
    p_pv   = result["p_pv"]
    p_wind = result["p_wind"]
    t_in   = result["t_indoor"][:T]

    grid_cost = float(np.sum(profiles["price"] * np.maximum(p_grid, 0)) * dt)
    chp_cost  = float(chp.fuel_cost * np.sum(p_chp) * dt)
    blr_cost  = float(blr.fuel_cost * np.sum(q_blr) * dt)

    re_avail = float(np.sum(profiles["pv_available"] + profiles["wind_available"]) * dt)
    re_used  = float(np.sum(p_pv + p_wind) * dt)

    emissions = float((chp.emission_factor * np.sum(p_chp) + blr.emission_factor * np.sum(q_blr)) * dt)

    return {
        "total_cost_INR":        round(grid_cost + chp_cost + blr_cost, 2),
        "grid_cost_INR":         round(grid_cost, 2),
        "fuel_cost_INR":         round(chp_cost + blr_cost, 2),
        "peak_grid_kW":          round(float(np.max(p_grid)), 1),
        "emissions_kgCO2":       round(emissions, 1),
        "battery_cycling_kWh":   round(float(np.sum(result["p_charge"] + result["p_discharge"]) * dt), 1),
        "tes_cycling_kWh":       round(float(np.sum(result["q_tes_ch"] + result["q_tes_dis"]) * dt), 1),
        "renewable_util_%":      round(re_used / re_avail * 100 if re_avail else 0, 1),
        "curtailment_kWh":       round(re_avail - re_used, 1),
        "mean_indoor_°C":        round(float(np.mean(t_in)), 1),
        "max_indoor_°C":         round(float(np.max(t_in)), 1),
        "min_indoor_°C":         round(float(np.min(t_in)), 1),
    }


def compute_flexibility(
    result: dict,
    cfg: VPPConfig,
    profiles: dict,
    mode: str,
    relax: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Return ``(flex_up, flex_down)`` arrays of length ``T`` (electrical kW).
    Uses identical nameplate ratings across Ideal and Constrained modes;
    only physical operational constraints differ.
    """
    T = cfg.T
    b, ev_c, h, chp = cfg.battery, cfg.ev, cfg.hvac, cfg.chp
    relaxed = {"battery", "chp_ramp", "ev", "hvac", "tes"} if mode == "ideal" else (relax or set())

    cop_t = result.get("cop_t", np.full(T, h.cop_rated))
    up = np.zeros(T)
    down = np.zeros(T)

    for t in range(T):
        # ── Upward flexibility (more generation / less load) ─────────
        if "battery" in relaxed:
            bat_up = b.p_discharge_max_kw - result["p_discharge"][t]
        else:
            soc = result["soc_bat"][t]
            bat_up = min(b.p_discharge_max_kw, (soc - b.soc_min) * b.capacity_kwh) - result["p_discharge"][t]

        if "chp_ramp" in relaxed:
            chp_up = chp.p_max_kw - result["p_gen"][t]
        else:
            prev = chp.p_init_kw if t == 0 else result["p_gen"][t - 1]
            max_reachable = min(chp.p_max_kw, prev + chp.ramp_up)
            chp_up = max_reachable - result["p_gen"][t]

        # HVAC load shedding headroom
        if "hvac" in relaxed:
            hvac_up = result["q_hvac"][t] / cop_t[t]
        else:
            # Can only shed cooling if indoor temp has margin below T_comfort_max
            margin = max(0.0, h.t_comfort_max - result["t_indoor"][t])
            max_shed_th = min(result["q_hvac"][t], margin * h.c_thermal)
            hvac_up = max_shed_th / cop_t[t]

        # EV deferral headroom
        if "ev" in relaxed:
            ev_up = result["p_ev"][t]
        else:
            ev_up = result["p_ev"][t] if t < ev_c.departure_hour - 1 else 0.0

        up[t] = max(bat_up, 0.0) + max(chp_up, 0.0) + max(hvac_up, 0.0) + max(ev_up, 0.0)

        # ── Downward flexibility (more load / less generation) ───────
        if "battery" in relaxed:
            bat_dn = b.p_charge_max_kw - result["p_charge"][t]
        else:
            soc = result["soc_bat"][t]
            bat_dn = min(b.p_charge_max_kw, (b.soc_max - soc) * b.capacity_kwh) - result["p_charge"][t]

        if "chp_ramp" in relaxed:
            chp_dn = result["p_gen"][t]
        else:
            prev = chp.p_init_kw if t == 0 else result["p_gen"][t - 1]
            min_reachable = max(chp.p_min_kw, prev - chp.ramp_down)
            chp_dn = result["p_gen"][t] - min_reachable

        hvac_dn = (h.q_max_kw - result["q_hvac"][t]) / cop_t[t]

        if "ev" in relaxed:
            ev_dn = ev_c.p_charge_max_kw - result["p_ev"][t]
        else:
            ev_dn = (ev_c.p_charge_max_kw * profiles["ev_available"][t]) - result["p_ev"][t]

        down[t] = max(bat_dn, 0.0) + max(chp_dn, 0.0) + max(hvac_dn, 0.0) + max(ev_dn, 0.0)

    return up, down


def flexibility_gap(
    ideal_result: dict,
    constrained_result: dict,
    cfg: VPPConfig,
    profiles: dict,
) -> dict:
    """Compute upward, downward, and total Flexibility Gap (%)."""
    up_i, dn_i = compute_flexibility(ideal_result, cfg, profiles, "ideal")
    up_c, dn_c = compute_flexibility(constrained_result, cfg, profiles, "constrained")

    total_i = float(np.sum(up_i) + np.sum(dn_i))
    total_c = float(np.sum(up_c) + np.sum(dn_c))

    return {
        "gap_up_%":    round((np.sum(up_i) - np.sum(up_c)) / np.sum(up_i) * 100, 1) if np.sum(up_i) else 0.0,
        "gap_down_%":  round((np.sum(dn_i) - np.sum(dn_c)) / np.sum(dn_i) * 100, 1) if np.sum(dn_i) else 0.0,
        "gap_total_%": round((total_i - total_c) / total_i * 100, 1) if total_i else 0.0,
        "flex_up_ideal":        up_i,
        "flex_up_constrained":  up_c,
        "flex_down_ideal":      dn_i,
        "flex_down_constrained": dn_c,
    }


def attribute_bottlenecks(
    ideal_result: dict,
    constrained_result: dict,
    cfg: VPPConfig,
    profiles: dict,
    run_fn,
) -> dict[str, float]:
    """
    Objective 7 of Report: Quantify how much each physical asset constraint
    contributes to the Flexibility Gap by relaxing one constraint group at a time.
    """
    base_fg = flexibility_gap(ideal_result, constrained_result, cfg, profiles)
    base_gap = base_fg["gap_total_%"]

    groups = {
        "Battery (SOC & η)": "battery",
        "CHP Ramp Rate":     "chp_ramp",
        "EV Availability":   "ev",
        "HVAC Comfort":      "hvac",
        "TES Heat Loss/SOC": "tes",
    }

    up_i, dn_i = compute_flexibility(ideal_result, cfg, profiles, "ideal")
    total_i = float(np.sum(up_i) + np.sum(dn_i))

    raw_reduction: dict[str, float] = {}
    for label, key in groups.items():
        res_rel = run_fn(cfg, profiles, mode="constrained", relax={key})
        up_r, dn_r = compute_flexibility(res_rel, cfg, profiles, "constrained", relax={key})
        gap_r = (total_i - float(np.sum(up_r) + np.sum(dn_r))) / total_i * 100 if total_i else 0.0
        raw_reduction[label] = max(0.0, base_gap - gap_r)

    total_red = sum(raw_reduction.values())
    if total_red > 0:
        return {k: round(v / total_red * 100, 1) for k, v in raw_reduction.items()}
    return {k: 0.0 for k in raw_reduction}


def run_sensitivity(
    cfg: VPPConfig,
    profiles: dict,
    run_fn,
    param_name: str,
    values: list | np.ndarray,
    setter,
) -> list[float]:
    """Sweep ``param_name`` through ``values``, returning total flexibility gap (%)."""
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
