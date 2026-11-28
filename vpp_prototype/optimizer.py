"""
Electro-Thermal VPP Energy Management System — Optimisation & Simulation
=========================================================================
Two dispatchers:
  1. ``run_optimisation`` — CVXPY-based LP for *ideal*, *constrained*, or
     *partially-relaxed* modes (used for asset-level bottleneck attribution).
  2. ``simulate_uncoordinated`` — rule-based dispatch (no central controller).

Coupled Physics:
  - Electrical balance: Grid + PV + Wind + CHP(e) + Batt_dis == Load + Batt_ch + EV + HVAC_e
  - Thermal balance:    CHP(th) + Boiler + TES_dis == Thermal_Load + TES_ch
  - Building envelope:  C_th dT_in/dt = (T_out - T_in)/R_th + Q_int - Q_hvac
  - Chiller COP(t):     COP_rated * (1 - k * max(0, T_out(t) - T_ref))
"""

from __future__ import annotations

import numpy as np
import cvxpy as cp

from config import VPPConfig

ALL_CONSTRAINTS = {"battery", "chp_ramp", "ev", "hvac", "tes"}


def _hourly_cop(cfg: VPPConfig, t_outdoor: np.ndarray, mode: str) -> np.ndarray:
    """Ambient-temperature-dependent chiller COP (ideal = constant rated COP)."""
    h = cfg.hvac
    if mode == "ideal":
        return np.full(cfg.T, h.cop_rated)
    derate = 1.0 - h.cop_temp_coeff * np.maximum(0.0, t_outdoor[:cfg.T] - h.t_ref_c)
    return np.maximum(1.5, h.cop_rated * derate)


def run_optimisation(
    cfg: VPPConfig,
    profiles: dict,
    mode: str = "constrained",
    relax: set[str] | None = None,
) -> dict:
    """
    Solve a 24-hour day-ahead electro-thermal VPP dispatch as an LP.

    Parameters
    ----------
    cfg      : VPPConfig — true nameplate asset ratings and weights
    profiles : dict      — exogenous hourly profiles
    mode     : ``'constrained'`` or ``'ideal'``
    relax    : optional set of constraint groups to relax from constrained mode:
               ``{'battery', 'chp_ramp', 'ev', 'hvac', 'tes'}``.
               When ``mode == 'ideal'``, all 5 groups are relaxed.
               Nameplate capacities remain identical across all modes.
    """
    T, dt = cfg.T, cfg.dt
    b, ev, h = cfg.battery, cfg.ev, cfg.hvac
    chp, blr, tes = cfg.chp, cfg.boiler, cfg.tes

    relaxed = set(ALL_CONSTRAINTS) if mode == "ideal" else (set(relax) if relax else set())

    # ── Decision variables (hourly) ──────────────────────────────────
    p_ch     = cp.Variable(T, nonneg=True, name="p_charge")
    p_dis    = cp.Variable(T, nonneg=True, name="p_discharge")
    p_chp    = cp.Variable(T, nonneg=True, name="p_chp")
    q_blr    = cp.Variable(T, nonneg=True, name="q_boiler")
    q_tes_ch = cp.Variable(T, nonneg=True, name="q_tes_ch")
    q_tes_dis= cp.Variable(T, nonneg=True, name="q_tes_dis")
    p_ev     = cp.Variable(T, nonneg=True, name="p_ev")
    q_hvac   = cp.Variable(T, nonneg=True, name="q_hvac")
    p_pv     = cp.Variable(T, nonneg=True, name="p_pv")
    p_wind   = cp.Variable(T, nonneg=True, name="p_wind")
    p_grid   = cp.Variable(T, name="p_grid")
    p_peak   = cp.Variable(nonneg=True, name="p_peak")

    # ── State variables ──────────────────────────────────────────────
    soc_b   = cp.Variable(T + 1, name="soc_bat")
    soc_ev  = cp.Variable(T + 1, name="soc_ev")
    soc_tes = cp.Variable(T + 1, name="soc_tes")
    t_in    = cp.Variable(T + 1, name="t_indoor")

    # ── Efficiencies (ideal / relaxed = lossless) ────────────────────
    eta_b_ch  = 1.0 if "battery" in relaxed else b.eta_charge
    eta_b_dis = 1.0 if "battery" in relaxed else b.eta_discharge
    eta_ev    = 1.0 if "ev" in relaxed else ev.eta_charge
    eta_t_ch  = 1.0 if "tes" in relaxed else tes.eta_charge
    eta_t_dis = 1.0 if "tes" in relaxed else tes.eta_discharge
    tes_loss  = 0.0 if "tes" in relaxed else tes.standby_loss_per_h

    cop_t = _hourly_cop(cfg, profiles["t_outdoor"], "ideal" if "hvac" in relaxed else "constrained")

    cons: list = [
        soc_b[0]   == b.soc_init,
        soc_ev[0]  == ev.soc_init,
        soc_tes[0] == tes.soc_init,
        t_in[0]    == h.t_init,
    ]

    # ── 1. Electrical Power Balance ──────────────────────────────────
    for t in range(T):
        p_hvac_e = q_hvac[t] / cop_t[t]
        cons.append(
            p_grid[t] + p_pv[t] + p_wind[t] + p_chp[t] + p_dis[t]
            == profiles["demand"][t] + p_ch[t] + p_ev[t] + p_hvac_e
        )

    # ── 2. Thermal Power Balance (CHP heat recovery + Boiler + TES) ──
    for t in range(T):
        q_chp_t = chp.heat_to_power * p_chp[t]
        cons.append(
            q_chp_t + q_blr[t] + q_tes_dis[t]
            == profiles["thermal_demand"][t] + q_tes_ch[t]
        )

    # ── 3. Battery SOC dynamics ──────────────────────────────────────
    for t in range(T):
        cons.append(
            soc_b[t + 1] == soc_b[t]
            + eta_b_ch * p_ch[t] * dt / b.capacity_kwh
            - p_dis[t] * dt / (eta_b_dis * b.capacity_kwh)
        )
    cons += [p_ch <= b.p_charge_max_kw, p_dis <= b.p_discharge_max_kw]
    if "battery" in relaxed:
        cons += [soc_b >= 0.0, soc_b <= 1.0]
    else:
        cons += [soc_b >= b.soc_min, soc_b <= b.soc_max]

    # ── 4. TES First-Law Energy Balance (with standby heat loss) ─────
    for t in range(T):
        cons.append(
            soc_tes[t + 1] == soc_tes[t] * (1.0 - tes_loss * dt)
            + eta_t_ch * q_tes_ch[t] * dt / tes.capacity_kwh
            - q_tes_dis[t] * dt / (eta_t_dis * tes.capacity_kwh)
        )
    cons += [q_tes_ch <= tes.q_charge_max_kw, q_tes_dis <= tes.q_discharge_max_kw]
    if "tes" in relaxed:
        cons += [soc_tes >= 0.0, soc_tes <= 1.0]
    else:
        cons += [soc_tes >= tes.soc_min, soc_tes <= tes.soc_max]

    # ── 5. CHP & Boiler capacity + ramp constraints ──────────────────
    cons += [p_chp <= chp.p_max_kw, q_blr <= blr.q_max_kw]
    if "chp_ramp" not in relaxed:
        cons.append(p_chp[0] - chp.p_init_kw <= chp.ramp_up * dt)
        cons.append(chp.p_init_kw - p_chp[0] <= chp.ramp_down * dt)
        for t in range(1, T):
            cons.append(p_chp[t] - p_chp[t - 1] <= chp.ramp_up * dt)
            cons.append(p_chp[t - 1] - p_chp[t] <= chp.ramp_down * dt)

    # ── 6. EV SOC dynamics & departure requirement ───────────────────
    for t in range(T):
        cons.append(
            soc_ev[t + 1] == soc_ev[t] + eta_ev * p_ev[t] * dt / ev.capacity_kwh
        )
    cons += [soc_ev >= 0.0, soc_ev <= 1.0]
    if "ev" in relaxed:
        cons.append(p_ev <= ev.p_charge_max_kw)
    else:
        cons.append(p_ev <= ev.p_charge_max_kw * profiles["ev_available"])
        if ev.departure_hour < T:
            cons.append(soc_ev[ev.departure_hour] >= ev.soc_required)

    # ── 7. Building Envelope RC Thermal Dynamics & Comfort Band ──────
    R, C = h.r_thermal, h.c_thermal
    alpha = 1.0 - dt / (R * C)
    for t in range(T):
        cons.append(
            t_in[t + 1] == t_in[t] * alpha
            + (profiles["t_outdoor"][t] / R + h.q_internal_kw - q_hvac[t]) * dt / C
        )
    cons.append(q_hvac <= h.q_max_kw)
    if "hvac" in relaxed:
        cons += [t_in >= 10.0, t_in <= 45.0]
    else:
        cons += [t_in >= h.t_comfort_min, t_in <= h.t_comfort_max]

    # ── 8. Renewables & Grid PCC Limits ──────────────────────────────
    cons += [
        p_pv <= profiles["pv_available"],
        p_wind <= profiles["wind_available"],
        p_grid <= cfg.grid.p_import_max_kw,
        p_grid >= -cfg.grid.p_export_max_kw,
    ]
    for t in range(T):
        cons.append(p_peak >= p_grid[t])

    # ── Multi-Objective Function (Report p. 11) ──────────────────────
    cost_grid   = cp.sum(cp.multiply(profiles["price"], p_grid)) * dt
    cost_chp    = chp.fuel_cost * cp.sum(p_chp) * dt
    cost_blr    = blr.fuel_cost * cp.sum(q_blr) * dt
    emissions   = (chp.emission_factor * cp.sum(p_chp) + blr.emission_factor * cp.sum(q_blr)) * dt
    degradation = cp.sum(p_ch + p_dis + 0.3 * (q_tes_ch + q_tes_dis)) * dt
    curtail     = (cp.sum(profiles["pv_available"] - p_pv)
                 + cp.sum(profiles["wind_available"] - p_wind)) * dt

    objective = cp.Minimize(
        cfg.w_cost * (cost_grid + cost_chp + cost_blr)
        + cfg.w_peak * p_peak
        + cfg.w_emission * emissions
        + cfg.w_degradation * degradation
        + cfg.w_curtailment * curtail
    )

    prob = cp.Problem(objective, cons)
    try:
        prob.solve(solver=cp.CLARABEL, verbose=False)
    except cp.SolverError:
        prob.solve(solver=cp.SCS, verbose=False)

    if prob.status not in ("optimal", "optimal_inaccurate"):
        print(f"⚠  Solver returned: {prob.status}")

    return {
        "p_charge":    np.asarray(p_ch.value, dtype=float),
        "p_discharge": np.asarray(p_dis.value, dtype=float),
        "p_gen":       np.asarray(p_chp.value, dtype=float),
        "q_chp":       np.asarray(p_chp.value, dtype=float) * chp.heat_to_power,
        "q_boiler":    np.asarray(q_blr.value, dtype=float),
        "q_tes_ch":    np.asarray(q_tes_ch.value, dtype=float),
        "q_tes_dis":   np.asarray(q_tes_dis.value, dtype=float),
        "p_ev":        np.asarray(p_ev.value, dtype=float),
        "q_hvac":      np.asarray(q_hvac.value, dtype=float),
        "p_pv":        np.asarray(p_pv.value, dtype=float),
        "p_wind":      np.asarray(p_wind.value, dtype=float),
        "p_grid":      np.asarray(p_grid.value, dtype=float),
        "soc_bat":     np.asarray(soc_b.value, dtype=float),
        "soc_ev":      np.asarray(soc_ev.value, dtype=float),
        "soc_tes":     np.asarray(soc_tes.value, dtype=float),
        "t_indoor":    np.asarray(t_in.value, dtype=float),
        "cop_t":       cop_t,
        "p_peak":      float(p_peak.value),
        "objective":   float(prob.value),
        "status":      prob.status,
    }


def simulate_uncoordinated(cfg: VPPConfig, profiles: dict) -> dict:
    """Rule-based local control for each electrical & thermal asset (no central EMS)."""
    T, dt = cfg.T, cfg.dt
    b, ev_c, h = cfg.battery, cfg.ev, cfg.hvac
    chp, blr, tes = cfg.chp, cfg.boiler, cfg.tes

    keys = [
        "p_charge", "p_discharge", "p_gen", "q_chp", "q_boiler",
        "q_tes_ch", "q_tes_dis", "p_ev", "q_hvac", "p_pv", "p_wind", "p_grid",
    ]
    r = {k: np.zeros(T) for k in keys}
    r["soc_bat"]  = np.zeros(T + 1)
    r["soc_ev"]   = np.zeros(T + 1)
    r["soc_tes"]  = np.zeros(T + 1)
    r["t_indoor"] = np.zeros(T + 1)
    r["soc_bat"][0]  = b.soc_init
    r["soc_ev"][0]   = ev_c.soc_init
    r["soc_tes"][0]  = tes.soc_init
    r["t_indoor"][0] = h.t_init

    cop_t = _hourly_cop(cfg, profiles["t_outdoor"], "constrained")
    r["cop_t"] = cop_t

    avg_price = float(np.mean(profiles["price"]))
    prev_chp  = chp.p_init_kw

    for t in range(T):
        r["p_pv"][t]   = profiles["pv_available"][t]
        r["p_wind"][t] = profiles["wind_available"][t]

        # HVAC bang-bang thermostat
        tin = r["t_indoor"][t]
        if tin > h.t_comfort_max - 0.5:
            r["q_hvac"][t] = h.q_max_kw
        elif tin < h.t_comfort_min + 0.5:
            r["q_hvac"][t] = 0.0
        else:
            r["q_hvac"][t] = h.q_max_kw * 0.5
        p_hvac_e = r["q_hvac"][t] / cop_t[t]

        # EV: immediate max charging when plugged in
        if profiles["ev_available"][t] > 0.5 and r["soc_ev"][t] < 0.95:
            r["p_ev"][t] = min(
                ev_c.p_charge_max_kw,
                (1.0 - r["soc_ev"][t]) * ev_c.capacity_kwh / dt,
            )

        # Battery: naive price-threshold cycling
        if profiles["price"][t] < avg_price * 0.85 and r["soc_bat"][t] < b.soc_max:
            r["p_charge"][t] = b.p_charge_max_kw * 0.5
        elif profiles["price"][t] > avg_price * 1.15 and r["soc_bat"][t] > b.soc_min:
            r["p_discharge"][t] = b.p_discharge_max_kw * 0.5

        # CHP runs at constant ~35% baseload; boiler covers remaining heat
        target_chp = chp.p_max_kw * 0.35
        ramp = np.clip(target_chp - prev_chp, -chp.ramp_down * dt, chp.ramp_up * dt)
        r["p_gen"][t] = np.clip(prev_chp + ramp, chp.p_min_kw, chp.p_max_kw)
        prev_chp = r["p_gen"][t]
        r["q_chp"][t] = r["p_gen"][t] * chp.heat_to_power

        heat_gap = profiles["thermal_demand"][t] - r["q_chp"][t]
        if heat_gap >= 0:
            r["q_boiler"][t] = min(blr.q_max_kw, heat_gap)
        else:
            # Excess CHP heat stored in TES if room available
            r["q_tes_ch"][t] = min(tes.q_charge_max_kw, -heat_gap)

        # Grid balances residual electricity
        supply = r["p_pv"][t] + r["p_wind"][t] + r["p_gen"][t] + r["p_discharge"][t]
        demand = profiles["demand"][t] + r["p_charge"][t] + r["p_ev"][t] + p_hvac_e
        r["p_grid"][t] = demand - supply

        # State updates
        r["soc_bat"][t + 1] = np.clip(
            r["soc_bat"][t]
            + b.eta_charge * r["p_charge"][t] * dt / b.capacity_kwh
            - r["p_discharge"][t] * dt / (b.eta_discharge * b.capacity_kwh),
            0.0, 1.0,
        )
        r["soc_ev"][t + 1] = np.clip(
            r["soc_ev"][t] + ev_c.eta_charge * r["p_ev"][t] * dt / ev_c.capacity_kwh,
            0.0, 1.0,
        )
        r["soc_tes"][t + 1] = np.clip(
            r["soc_tes"][t] * (1.0 - tes.standby_loss_per_h * dt)
            + tes.eta_charge * r["q_tes_ch"][t] * dt / tes.capacity_kwh
            - r["q_tes_dis"][t] * dt / (tes.eta_discharge * tes.capacity_kwh),
            0.0, 1.0,
        )
        q_load = (profiles["t_outdoor"][t] - r["t_indoor"][t]) / h.r_thermal + h.q_internal_kw
        r["t_indoor"][t + 1] = r["t_indoor"][t] + (q_load - r["q_hvac"][t]) * dt / h.c_thermal

    r["p_peak"] = float(np.max(r["p_grid"]))
    r["objective"] = float(
        np.sum(profiles["price"] * np.maximum(r["p_grid"], 0) * dt)
        + chp.fuel_cost * np.sum(r["p_gen"]) * dt
        + blr.fuel_cost * np.sum(r["q_boiler"]) * dt
    )
    r["status"] = "simulated"
    return r
