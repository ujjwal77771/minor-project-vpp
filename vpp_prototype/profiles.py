"""
Profile generation & official real-world data loader
=====================================================
Supports two data sources:
  1. ``official`` (default): Real hourly meteorological data for BIT Mesra,
     Ranchi (23.4123° N, 85.4399° E) from the Open-Meteo ERA5 Archive API
     (``data/official_vpp_data.csv``), paired with:
       - Indian institutional/campus electrical & thermal load profiles (IST)
       - JBVNL / CERC-aligned Time-of-Day (ToD) electricity tariff (₹/kWh)
  2. ``synthetic``: Reproducible synthetic 24-hour profiles.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
DEFAULT_CSV = DATA_DIR / "official_vpp_data.csv"


def _pv_from_irradiance(
    ghi_wm2: np.ndarray,
    t_amb_c: np.ndarray,
    pv_capacity_kw: float,
    noct: float = 45.0,
    gamma: float = 0.004,
) -> np.ndarray:
    """Convert GHI (W/m²) & ambient temp (°C) to PV output (kW) with thermal derating."""
    t_cell = t_amb_c + ((noct - 20.0) / 800.0) * ghi_wm2
    temp_factor = np.maximum(0.0, 1.0 - gamma * (t_cell - 25.0))
    p_pv = pv_capacity_kw * (ghi_wm2 / 1000.0) * temp_factor
    return np.clip(p_pv, 0.0, pv_capacity_kw)


def _wind_from_speed(
    wind_ms: np.ndarray,
    wind_capacity_kw: float,
    v_in: float = 3.0,
    v_rated: float = 12.0,
    v_out: float = 25.0,
) -> np.ndarray:
    """Standard cubic wind turbine power curve."""
    cf = np.zeros_like(wind_ms, dtype=float)
    ramp = (wind_ms >= v_in) & (wind_ms < v_rated)
    rated = (wind_ms >= v_rated) & (wind_ms <= v_out)
    cf[ramp] = ((wind_ms[ramp] - v_in) / (v_rated - v_in)) ** 3
    cf[rated] = 1.0
    return np.clip(wind_capacity_kw * cf, 0.0, wind_capacity_kw)


def _indian_tod_tariff(hours: np.ndarray) -> np.ndarray:
    """
    JBVNL / CERC-aligned Indian Commercial HT Time-of-Day tariff (₹/kWh):
      - Off-peak (22:00–06:00): ₹5.50 / kWh
      - Normal   (06:00–17:00): ₹7.00 / kWh
      - Peak     (17:00–22:00): ₹8.80 / kWh
    """
    price = np.full_like(hours, 7.00, dtype=float)
    price[(hours >= 22) | (hours < 6)] = 5.50
    price[(hours >= 17) & (hours < 22)] = 8.80
    return price


def _campus_loads_ist(hours: np.ndarray, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """
    Representative Indian campus/commercial microgrid electrical & thermal
    (hot water / process heat) load profiles aligned to IST hours.
    """
    rng = np.random.default_rng(seed)
    # Electrical demand: daytime academic/commercial activity + evening hostel peak
    e_load = (
        95.0
        + 35.0 * np.exp(-0.5 * ((hours - 13) / 3.5) ** 2)
        + 40.0 * np.exp(-0.5 * ((hours - 20) / 2.5) ** 2)
        + rng.normal(0, 3.0, len(hours))
    )
    e_load = np.clip(e_load, 65.0, 180.0)

    # Thermal demand (hot water / kitchen / process heating): morning & evening peaks
    q_heat = (
        30.0
        + 45.0 * np.exp(-0.5 * ((hours - 7) / 2.0) ** 2)
        + 40.0 * np.exp(-0.5 * ((hours - 19) / 2.5) ** 2)
        + rng.normal(0, 2.0, len(hours))
    )
    q_heat = np.clip(q_heat, 20.0, 100.0)
    return e_load, q_heat


def fetch_official_ranchi_weather(
    date: str = "2025-05-15",
    lat: float = 23.4123,
    lon: float = 85.4399,
    save_path: Path = DEFAULT_CSV,
) -> pd.DataFrame:
    """Fetch 24-hour official Open-Meteo ERA5 weather for BIT Mesra, Ranchi."""
    om_url = (
        f"https://archive-api.open-meteo.com/v1/archive"
        f"?latitude={lat}&longitude={lon}"
        f"&start_date={date}&end_date={date}"
        f"&hourly=temperature_2m,shortwave_radiation,wind_speed_100m"
        f"&wind_speed_unit=ms&timezone=Asia/Kolkata"
    )
    with urllib.request.urlopen(om_url, timeout=15) as resp:
        om = json.loads(resp.read())["hourly"]

    hours = np.arange(24, dtype=float)
    e_load, q_heat = _campus_loads_ist(hours)
    tariff = _indian_tod_tariff(hours)

    df = pd.DataFrame({
        "hour": np.arange(24),
        "timestamp_ist": om["time"][:24],
        "t_outdoor_c": np.asarray(om["temperature_2m"][:24], dtype=float),
        "ghi_wm2": np.asarray(om["shortwave_radiation"][:24], dtype=float),
        "wind_speed_100m_ms": np.asarray(om["wind_speed_100m"][:24], dtype=float),
        "demand_kw": np.round(e_load, 2),
        "thermal_demand_kw": np.round(q_heat, 2),
        "tariff_inr_kwh": tariff,
    })

    save_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(save_path, index=False)
    return df


def load_official_profiles(cfg, csv_path: Path = DEFAULT_CSV) -> dict:
    """Load cached Ranchi weather + Indian ToD tariff + campus loads."""
    if not csv_path.exists():
        df = fetch_official_ranchi_weather(save_path=csv_path)
    else:
        df = pd.read_csv(csv_path)
        # Upgrade legacy CSV schema if needed
        if "tariff_inr_kwh" not in df.columns or "thermal_demand_kw" not in df.columns:
            hours = np.arange(len(df), dtype=float)
            e_load, q_heat = _campus_loads_ist(hours)
            df["demand_kw"] = np.round(e_load, 2)
            df["thermal_demand_kw"] = np.round(q_heat, 2)
            df["tariff_inr_kwh"] = _indian_tod_tariff(hours)
            df.to_csv(csv_path, index=False)

    T = cfg.T
    hours = np.arange(T, dtype=float)

    demand = df["demand_kw"].to_numpy(dtype=float)[:T]
    thermal_demand = df["thermal_demand_kw"].to_numpy(dtype=float)[:T]
    t_outdoor = df["t_outdoor_c"].to_numpy(dtype=float)[:T]
    ghi = df["ghi_wm2"].to_numpy(dtype=float)[:T]
    wind_ms = df["wind_speed_100m_ms"].to_numpy(dtype=float)[:T]
    price = df["tariff_inr_kwh"].to_numpy(dtype=float)[:T]

    pv = _pv_from_irradiance(ghi, t_outdoor, cfg.renewable.pv_capacity_kw)
    wind = _wind_from_speed(wind_ms, cfg.renewable.wind_capacity_kw)

    ev_avail = np.zeros(T)
    arr, dep = cfg.ev.arrival_hour, cfg.ev.departure_hour
    for t in range(T):
        if arr > dep:
            ev_avail[t] = 1.0 if (t >= arr or t < dep) else 0.0
        else:
            ev_avail[t] = 1.0 if (arr <= t < dep) else 0.0

    return {
        "demand": demand,
        "thermal_demand": thermal_demand,
        "pv_available": pv,
        "wind_available": wind,
        "price": price,
        "t_outdoor": t_outdoor,
        "ev_available": ev_avail,
        "hours": hours,
        "source": "Official Ranchi Weather (Open-Meteo ERA5) + JBVNL ToD Tariff",
    }


def generate_profiles(cfg, seed: int = 42, source: str = "official") -> dict:
    """Return 24-hour exogenous profiles for the electro-thermal VPP."""
    if source == "official":
        return load_official_profiles(cfg)

    rng = np.random.default_rng(seed)
    T = cfg.T
    hours = np.arange(T, dtype=float)

    demand, thermal_demand = _campus_loads_ist(hours, seed=seed)
    price = _indian_tod_tariff(hours)

    pv = np.zeros(T)
    for t in range(T):
        if 6 <= t <= 18:
            pv[t] = cfg.renewable.pv_capacity_kw * np.sin(np.pi * (t - 6) / 12)
    pv = np.clip(pv * (0.85 + 0.15 * rng.random(T)), 0, cfg.renewable.pv_capacity_kw)

    wind_cf = 0.30 + 0.20 * np.sin(2 * np.pi * (hours + 4) / 24)
    wind = np.clip(cfg.renewable.wind_capacity_kw * wind_cf * (0.70 + 0.30 * rng.random(T)),
                   0, cfg.renewable.wind_capacity_kw)

    t_outdoor = 28.0 + 8.0 * np.sin(2 * np.pi * (hours - 14) / 24) + rng.normal(0, 0.8, T)

    ev_avail = np.zeros(T)
    arr, dep = cfg.ev.arrival_hour, cfg.ev.departure_hour
    for t in range(T):
        if arr > dep:
            ev_avail[t] = 1.0 if (t >= arr or t < dep) else 0.0
        else:
            ev_avail[t] = 1.0 if (arr <= t < dep) else 0.0

    return {
        "demand": demand,
        "thermal_demand": thermal_demand,
        "pv_available": pv,
        "wind_available": wind,
        "price": price,
        "t_outdoor": t_outdoor,
        "ev_available": ev_avail,
        "hours": hours,
        "source": "Synthetic (seed=42)",
    }
