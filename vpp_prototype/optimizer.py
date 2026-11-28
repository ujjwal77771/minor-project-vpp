"""
VPP Energy Management System — Optimisation & Simulation
=========================================================
Two dispatchers:
  1. ``run_optimisation`` — CVXPY-based LP for *ideal* and *constrained* modes
  2. ``simulate_uncoordinated`` — rule-based dispatch (no central controller)

The LP formulation follows Lamari et al. [5] for the multi-objective EMS,
Wuijts et al. [6] for ramp constraints, Wang et al. [7] for thermal
dynamics, Thie et al. [8] for EV charging, and Qiu et al. [10] for the
aggregated power-balance equation.
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp

from config import VPPConfig


# ═══════════════════════════════════════════════════════════════════════
#  LP-based optimal dispatch
# ═══════════════════════════════════════════════════════════════════════

def run_optimisation(
    cfg: VPPConfig,
    profiles: dict,
    mode: str = "constrained",
) -> dict:
    """
    Solve a 24-hour day-ahead VPP dispatch as a linear programme.

    Parameters
    ----------
    cfg      : VPPConfig — asset ratings and weights
    profiles : dict      — exogenous hourly profiles
    mode     : ``'constrained'`` or ``'ideal'``

    Returns
    -------
    dict with NumPy arrays for every decision / state variable, plus
    ``objective``, ``status``, and ``p_peak``.
    """
    T, dt = cfg.T, cfg.dt
    b, ev, h, g = cfg.battery, cfg.ev, cfg.hvac, cfg.generator

    # ── Decision variables (hourly) ──────────────────────────────────
    p_ch   = cp.Variable(T, nonneg=True, name="p_charge")
    p_dis  = cp.Variable(T, nonneg=True, name="p_discharge")
    p_gen  = cp.Variable(T, nonneg=True, name="p_gen")
    p_ev   = cp.Variable(T, nonneg=True, name="p_ev")
    q_hvac = cp.Variable(T, nonneg=True, name="q_hvac")
    p_pv   = cp.Variable(T, nonneg=True, name="p_pv")
    p_wind = cp.Variable(T, nonneg=True, name="p_wind")
    p_grid = cp.Variable(T, name="p_grid")        # signed (import +)
    p_peak = cp.Variable(nonneg=True, name="p_peak")

    # ── State variables ──────────────────────────────────────────────
    soc_b  = cp.Variable(T + 1, name="soc_bat")
    soc_ev = cp.Variable(T + 1, name="soc_ev")
    t_in   = cp.Variable(T + 1, name="t_indoor")

    # ── Efficiency (ideal = lossless, constrained = real) ────────────
    if mode == "ideal":
        eta_ch, eta_dis, eta_ev = 1.0, 1.0, 1.0
    else:
        eta_ch, eta_dis, eta_ev = b.eta_charge, b.eta_discharge, ev.eta_charge

    cons: list = []

    # ── Initial conditions ───────────────────────────────────────────
    cons += [
        soc_b[0]  == b.soc_init,
        soc_ev[0] == ev.soc_init,
        t_in[0]   == h.t_init,
    ]

    # ── Power balance  (Eq. from report p. 5 / [10]) ────────────────
    p_hvac_e = q_hvac / h.cop                      # electrical equiv.
    for t in range(T):
        cons.append(
            p_grid[t] + p_pv[t] + p_wind[t] + p_gen[t] + p_dis[t]
            == profiles["demand"][t] + p_ch[t] + p_ev[t] + p_hvac_e[t]
        )

    # ── Battery SOC dynamics  [5] ────────────────────────────────────
    for t in range(T):
        cons.append(
            soc_b[t + 1] == soc_b[t]
            + eta_ch  * p_ch[t]  * dt / b.capacity_kwh
            - p_dis[t] * dt / (eta_dis * b.capacity_kwh)
        )

    # ── EV SOC dynamics  [8] ─────────────────────────────────────────
    for t in range(T):
        cons.append(
            soc_ev[t + 1] == soc_ev[t]
            + eta_ev * p_ev[t] * dt / ev.capacity_kwh
        )

    # ── Thermal dynamics  [7]  ───────────────────────────────────────
    #   C dT/dt = (T_out − T_in)/R + Q_int − Q_hvac
    R, C = h.r_thermal, h.c_thermal
    alpha = 1.0 - dt / (R * C)                     # decay factor
    for t in range(T):
        cons.append(
            t_in[t + 1] == t_in[t] * alpha
            + (profiles["t_outdoor"][t] / R + h.q_internal_kw - q_hvac[t]) * dt / C
        )

    # ── Renewable upper bounds  [9, 10] ──────────────────────────────
    cons += [p_pv <= profiles["pv_available"],
             p_wind <= profiles["wind_available"]]

    # ── Grid limits & peak tracking ──────────────────────────────────
    cons += [p_grid <=  cfg.grid.p_import_max_kw,
             p_grid >= -cfg.grid.p_export_max_kw]
    for t in range(T):
        cons.append(p_peak >= p_grid[t])

    # ═════════════════════════════════════════════════════════════════
    #  Mode-specific constraint sets
    # ═════════════════════════════════════════════════════════════════
    if mode == "constrained":
        # Battery  [5]
        cons += [soc_b >= b.soc_min, soc_b <= b.soc_max,
                 p_ch  <= b.p_charge_max_kw,
                 p_dis <= b.p_discharge_max_kw]

        # Generator output + ramp  [6]
        cons.append(p_gen <= g.p_max_kw)
        cons.append(p_gen[0] - g.p_init_kw <=  g.ramp_up * dt)
        cons.append(g.p_init_kw - p_gen[0]  <=  g.ramp_down * dt)
        for t in range(1, T):
            cons.append(p_gen[t] - p_gen[t - 1] <=  g.ramp_up * dt)
            cons.append(p_gen[t - 1] - p_gen[t] <=  g.ramp_down * dt)

        # EV availability + departure SOC  [8]
        cons += [p_ev <= ev.p_charge_max_kw * profiles["ev_available"],
                 soc_ev >= 0, soc_ev <= 1.0]
        if ev.departure_hour < T:
            cons.append(soc_ev[ev.departure_hour] >= ev.soc_required)

        # HVAC comfort  [7]
        cons += [t_in >= h.t_comfort_min, t_in <= h.t_comfort_max,
                 q_hvac <= h.q_max_kw]

    else:  # ──── ideal (relaxed) ─────────────────────────────────────
        # Battery: full 0–100 % SOC range, 2× power headroom
        cons += [soc_b >= 0, soc_b <= 1.0,
                 p_ch  <= b.p_charge_max_kw * 2.0,
                 p_dis <= b.p_discharge_max_kw * 2.0]

        # Generator: 1.5× headroom, NO ramp limits
        cons.append(p_gen <= g.p_max_kw * 1.5)

        # EV: always available, 2× charger, no departure SOC
        cons += [p_ev <= ev.p_charge_max_kw * 2.0,
                 soc_ev >= 0, soc_ev <= 1.0]

        # HVAC: very wide comfort band, 2× capacity
        cons += [t_in >= 10.0, t_in <= 45.0,
                 q_hvac <= h.q_max_kw * 2.0]

    # ═════════════════════════════════════════════════════════════════
    #  Multi-objective function  (Eq. from report p. 11 / [5])
    # ═════════════════════════════════════════════════════════════════
    cost_grid   = cp.sum(cp.multiply(profiles["price"], p_grid)) * dt
    cost_gen    = g.fuel_cost * cp.sum(p_gen) * dt
    emissions   = g.emission_factor * cp.sum(p_gen) * dt
    degradation = cp.sum(p_ch + p_dis) * dt
    curtail     = (cp.sum(profiles["pv_available"] - p_pv)
                 + cp.sum(profiles["wind_available"] - p_wind)) * dt

    objective = cp.Minimize(
        cfg.w_cost        * (cost_grid + cost_gen)
        + cfg.w_peak      * p_peak
        + cfg.w_emission  * emissions
        + cfg.w_degradation * degradation
        + cfg.w_curtailment * curtail
    )

    prob = cp.Problem(objective, cons)

    # Solve — CLARABEL ships with cvxpy ≥ 1.4
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
    except cp.SolverError:
        prob.solve(solver=cp.SCS, verbose=False)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        print(f"⚠  Solver returned: {prob.status}")

    return {
        "p_charge":    np.asarray(p_ch.value,   dtype=float),
        "p_discharge": np.asarray(p_dis.value,  dtype=float),
        "p_gen":       np.asarray(p_gen.value,   dtype=float),
        "p_ev":        np.asarray(p_ev.value,    dtype=float),
        "q_hvac":      np.asarray(q_hvac.value,  dtype=float),
        "p_pv":        np.asarray(p_pv.value,    dtype=float),
        "p_wind":      np.asarray(p_wind.value,  dtype=float),
        "p_grid":      np.asarray(p_grid.value,  dtype=float),
        "soc_bat":     np.asarray(soc_b.value,   dtype=float),
        "soc_ev":      np.asarray(soc_ev.value,  dtype=float),
        "t_indoor":    np.asarray(t_in.value,    dtype=float),
        "p_peak":      float(p_peak.value),
        "objective":   float(prob.value),
        "status":      prob.status,
    }


# ═══════════════════════════════════════════════════════════════════════
#  Rule-based uncoordinated dispatch
# ═══════════════════════════════════════════════════════════════════════

def simulate_uncoordinated(cfg: VPPConfig, profiles: dict) -> dict:
    """
    Each asset follows its own local control rule — no central EMS.
    """
    T, dt = cfg.T, cfg.dt
    b, ev_c, h, g = cfg.battery, cfg.ev, cfg.hvac, cfg.generator

    keys = ["p_charge", "p_discharge", "p_gen", "p_ev",
            "q_hvac", "p_pv", "p_wind", "p_grid"]
    r = {k: np.zeros(T) for k in keys}
    r["soc_bat"]  = np.zeros(T + 1)
    r["soc_ev"]   = np.zeros(T + 1)
    r["t_indoor"] = np.zeros(T + 1)
    r["soc_bat"][0]  = b.soc_init
    r["soc_ev"][0]   = ev_c.soc_init
    r["t_indoor"][0] = h.t_init

    avg_price = float(np.mean(profiles["price"]))
    prev_gen  = g.p_init_kw

    for t in range(T):
        # ── Renewables: use everything available ─────────────────────
        r["p_pv"][t]   = profiles["pv_available"][t]
        r["p_wind"][t] = profiles["wind_available"][t]

        # ── HVAC: bang-bang thermostat ────────────────────────────────
        tin = r["t_indoor"][t]
        if tin > h.t_comfort_max - 0.5:
            r["q_hvac"][t] = h.q_max_kw
        elif tin < h.t_comfort_min + 0.5:
            r["q_hvac"][t] = 0.0
        else:
            r["q_hvac"][t] = h.q_max_kw * 0.5

        p_hvac_e = r["q_hvac"][t] / h.cop

        # ── EV: charge at max whenever plugged in ────────────────────
        if profiles["ev_available"][t] > 0.5 and r["soc_ev"][t] < 0.95:
            r["p_ev"][t] = min(
                ev_c.p_charge_max_kw,
                (1.0 - r["soc_ev"][t]) * ev_c.capacity_kwh / dt,
            )
        else:
            r["p_ev"][t] = 0.0

        # ── Battery: simple time-of-use arbitrage ────────────────────
        if profiles["price"][t] < avg_price * 0.80 and r["soc_bat"][t] < b.soc_max:
            r["p_charge"][t] = b.p_charge_max_kw * 0.5
        elif profiles["price"][t] > avg_price * 1.20 and r["soc_bat"][t] > b.soc_min:
            r["p_discharge"][t] = b.p_discharge_max_kw * 0.5

        # ── Generator: constant 40 % output ──────────────────────────
        target = g.p_max_kw * 0.40
        ramp   = np.clip(target - prev_gen, -g.ramp_down * dt, g.ramp_up * dt)
        r["p_gen"][t] = np.clip(prev_gen + ramp, g.p_min_kw, g.p_max_kw)
        prev_gen = r["p_gen"][t]

        # ── Grid balances the residual ───────────────────────────────
        supply = r["p_pv"][t] + r["p_wind"][t] + r["p_gen"][t] + r["p_discharge"][t]
        demand = profiles["demand"][t] + r["p_charge"][t] + r["p_ev"][t] + p_hvac_e
        r["p_grid"][t] = demand - supply

        # ── State updates ────────────────────────────────────────────
        r["soc_bat"][t + 1] = np.clip(
            r["soc_bat"][t]
            + b.eta_charge * r["p_charge"][t] * dt / b.capacity_kwh
            - r["p_discharge"][t] * dt / (b.eta_discharge * b.capacity_kwh),
            0.0, 1.0,
        )
        r["soc_ev"][t + 1] = np.clip(
            r["soc_ev"][t]
            + ev_c.eta_charge * r["p_ev"][t] * dt / ev_c.capacity_kwh,
            0.0, 1.0,
        )
        q_load = (profiles["t_outdoor"][t] - r["t_indoor"][t]) / h.r_thermal + h.q_internal_kw
        r["t_indoor"][t + 1] = r["t_indoor"][t] + (q_load - r["q_hvac"][t]) * dt / h.c_thermal

    r["p_peak"]    = float(np.max(r["p_grid"]))
    r["objective"] = float(
        np.sum(profiles["price"] * np.maximum(r["p_grid"], 0) * dt)
        + g.fuel_cost * np.sum(r["p_gen"]) * dt
    )
    r["status"] = "simulated"
    return r

