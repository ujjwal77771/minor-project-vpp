"""
Synthetic 24-hour profile generation
=====================================
Creates reproducible hourly demand, solar PV, wind, electricity price,
outdoor temperature and EV availability profiles for one representative day.
"""

import numpy as np


def generate_profiles(cfg, seed: int = 42) -> dict:
    """
    Return a dict of NumPy arrays, each of length ``cfg.T``, representing
    the exogenous inputs to the VPP simulation.

    Parameters
    ----------
    cfg  : VPPConfig
    seed : RNG seed for reproducibility
    """
    rng = np.random.default_rng(seed)
    T = cfg.T
    hours = np.arange(T, dtype=float)

    # ── Electricity demand (kW) ──────────────────────────────────────
    #   Residential + commercial mix: morning and evening peaks
    demand = (
        120.0
        + 30.0 * np.sin(2 * np.pi * (hours - 6) / 24)       # diurnal shape
        + 20.0 * np.exp(-0.5 * ((hours - 19) / 2) ** 2)      # evening peak
        + rng.normal(0, 5, T)                                  # noise
    )
    demand = np.clip(demand, 60, 220)

    # ── Solar PV availability (kW) ───────────────────────────────────
    pv = np.zeros(T)
    for t in range(T):
        if 6 <= t <= 18:
            pv[t] = cfg.renewable.pv_capacity_kw * np.sin(np.pi * (t - 6) / 12)
    pv *= 0.85 + 0.15 * rng.random(T)          # cloud variability
    pv = np.clip(pv, 0, cfg.renewable.pv_capacity_kw)

    # ── Wind availability (kW) ───────────────────────────────────────
    wind_cf = 0.30 + 0.20 * np.sin(2 * np.pi * (hours + 4) / 24)
    wind = cfg.renewable.wind_capacity_kw * wind_cf * (0.70 + 0.30 * rng.random(T))
    wind = np.clip(wind, 0, cfg.renewable.wind_capacity_kw)

    # ── Electricity price ($/kWh) — time-of-use ──────────────────────
    price = np.where(
        (hours >= 9) & (hours <= 21),
        0.15 + 0.10 * np.sin(np.pi * (hours - 9) / 12),      # on-peak
        0.06 + 0.02 * rng.random(T),                           # off-peak
    )

    # ── Outdoor temperature (°C) — summer day in Ranchi, India ───────
    t_outdoor = (
        28.0
        + 8.0 * np.sin(2 * np.pi * (hours - 14) / 24)
        + rng.normal(0, 0.8, T)
    )

    # ── EV availability (binary) ─────────────────────────────────────
    ev_avail = np.zeros(T)
    arr, dep = cfg.ev.arrival_hour, cfg.ev.departure_hour
    for t in range(T):
        if arr > dep:                       # overnight (e.g. 18→07)
            ev_avail[t] = 1.0 if (t >= arr or t < dep) else 0.0
        else:
            ev_avail[t] = 1.0 if (arr <= t < dep) else 0.0

    return {
        "demand": demand,
        "pv_available": pv,
        "wind_available": wind,
        "price": price,
        "t_outdoor": t_outdoor,
        "ev_available": ev_avail,
        "hours": hours,
    }

