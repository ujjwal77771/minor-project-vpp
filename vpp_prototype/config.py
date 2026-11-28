"""
Virtual Power Plant Prototype – Central Configuration
======================================================
Dataclass-based parameter store for every electrical & thermal VPP asset,
the external grid, and the multi-objective optimisation weights.

Aligned with MIDSEM_REPORT.pdf (pp. 6–11):
- Electrical assets: Solar PV, Wind, Battery BESS, EV, CHP, Grid
- Thermal assets:    CHP (heat recovery), Gas Boiler, Thermal Energy Storage (TES), HVAC
"""

from dataclasses import dataclass, field


@dataclass
class BatteryConfig:
    """Lithium-ion BESS with linear efficiency and fixed SOC bounds [5]."""
    capacity_kwh: float = 200.0
    soc_min: float = 0.15
    soc_max: float = 0.90
    soc_init: float = 0.50
    p_charge_max_kw: float = 50.0
    p_discharge_max_kw: float = 50.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95


@dataclass
class EVConfig:
    """Aggregated EV fleet (single-equivalent representation) [8]."""
    capacity_kwh: float = 60.0
    soc_init: float = 0.30
    soc_required: float = 0.80
    p_charge_max_kw: float = 11.0
    eta_charge: float = 0.93
    arrival_hour: int = 18
    departure_hour: int = 7


@dataclass
class HVACConfig:
    """Single-zone lumped-capacitance building thermal model [7]."""
    q_max_kw: float = 25.0        # maximum cooling thermal capacity [kW_th]
    cop_rated: float = 3.5        # rated COP at T_ref = 25 °C
    t_ref_c: float = 25.0
    cop_temp_coeff: float = 0.025 # COP drop per °C above T_ref (thermodynamic derating)
    c_thermal: float = 2.5        # thermal capacitance [kWh / °C]
    r_thermal: float = 1.4        # building envelope thermal resistance [°C / kW]
    t_comfort_min: float = 22.0   # comfort lower bound [°C]
    t_comfort_max: float = 26.0   # comfort upper bound [°C]
    t_init: float = 24.0
    q_internal_kw: float = 2.5    # internal heat gains [kW_th]


@dataclass
class CHPConfig:
    """Combined Heat & Power (gas microturbine/engine) with ramp limits [6]."""
    p_min_kw: float = 0.0
    p_max_kw: float = 80.0        # electrical capacity [kW_e]
    heat_to_power: float = 1.25   # recovered heat Q_chp = alpha * P_chp [kW_th / kW_e]
    ramp_up: float = 20.0         # max electrical ramp up [kW_e / h]
    ramp_down: float = 20.0       # max electrical ramp down [kW_e / h]
    fuel_cost: float = 6.50       # ₹ / kWh_e equivalent
    emission_factor: float = 0.45 # kg CO₂ / kWh_e
    p_init_kw: float = 30.0


@dataclass
class BoilerConfig:
    """Auxiliary gas-fired boiler for thermal peak shaving."""
    q_max_kw: float = 80.0        # thermal capacity [kW_th]
    eta_thermal: float = 0.88     # first-law thermal efficiency
    fuel_cost: float = 3.20       # ₹ / kWh_th
    emission_factor: float = 0.22 # kg CO₂ / kWh_th


@dataclass
class TESConfig:
    """Sensible-heat Thermal Energy Storage tank (hot water / PCM)."""
    capacity_kwh: float = 150.0   # thermal energy capacity [kWh_th]
    soc_min: float = 0.10
    soc_max: float = 0.95
    soc_init: float = 0.40
    q_charge_max_kw: float = 40.0
    q_discharge_max_kw: float = 40.0
    eta_charge: float = 0.95
    eta_discharge: float = 0.95
    standby_loss_per_h: float = 0.015  # 1.5%/h first-law heat loss to ambient


@dataclass
class RenewableConfig:
    """Solar PV array + wind turbine rated nameplate capacities."""
    pv_capacity_kw: float = 150.0
    wind_capacity_kw: float = 60.0


@dataclass
class GridConfig:
    """Point-of-common-coupling limits with the external grid."""
    p_import_max_kw: float = 200.0
    p_export_max_kw: float = 100.0


@dataclass
class VPPConfig:
    """Top-level simulation configuration (24-hour day-ahead schedule)."""
    T: int = 24
    dt: float = 1.0

    # Multi-objective optimisation weights (Report p. 11)
    w_cost: float = 1.0
    w_peak: float = 2.0           # ₹/kW peak demand charge weighting
    w_emission: float = 1.5       # ₹/kg CO₂ carbon penalty weighting
    w_degradation: float = 0.5    # ₹/kWh battery & TES cycling wear
    w_curtailment: float = 1.0    # ₹/kWh renewable curtailment penalty

    battery: BatteryConfig = field(default_factory=BatteryConfig)
    ev: EVConfig = field(default_factory=EVConfig)
    hvac: HVACConfig = field(default_factory=HVACConfig)
    chp: CHPConfig = field(default_factory=CHPConfig)
    boiler: BoilerConfig = field(default_factory=BoilerConfig)
    tes: TESConfig = field(default_factory=TESConfig)
    renewable: RenewableConfig = field(default_factory=RenewableConfig)
    grid: GridConfig = field(default_factory=GridConfig)
