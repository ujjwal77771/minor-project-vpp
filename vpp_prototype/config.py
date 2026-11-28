"""
Virtual Power Plant Prototype – Central Configuration
======================================================
Dataclass-based parameter store for every VPP asset, the external grid,
and the multi-objective optimisation weights.

References
----------
[5] Lamari et al., Energy Sci. Eng. 2022  — battery SOC / efficiency model
[6] Wuijts et al., Energy Systems 2024    — generator ramp-rate model
[7] Wang et al., IET GTD 2019             — lumped thermal HVAC model
[8] Thie et al., Energies 2021            — EV SOC-dependent charging
"""

from dataclasses import dataclass, field


# ── Individual asset parameter blocks ────────────────────────────────────

@dataclass
class BatteryConfig:
    """Lithium-ion BESS with linear efficiency and fixed SOC bounds."""
    capacity_kwh: float = 200.0
    soc_min: float = 0.10          # lower SOC safety limit
    soc_max: float = 0.90          # upper SOC safety limit
    soc_init: float = 0.50
    p_charge_max_kw: float = 50.0
    p_discharge_max_kw: float = 50.0
    eta_charge: float = 0.95       # one-way charging efficiency
    eta_discharge: float = 0.95    # one-way discharging efficiency


@dataclass
class EVConfig:
    """Aggregated EV fleet (single-equivalent representation)."""
    capacity_kwh: float = 60.0
    soc_init: float = 0.30
    soc_required: float = 0.80    # minimum SOC at departure
    p_charge_max_kw: float = 11.0 # Level-2 AC charger
    eta_charge: float = 0.93
    arrival_hour: int = 18        # plugs in at 18:00
    departure_hour: int = 7       # unplugs  at 07:00


@dataclass
class HVACConfig:
    """Single-zone lumped-capacitance cooling model."""
    q_max_kw: float = 20.0        # maximum cooling capacity
    cop: float = 3.5              # coefficient of performance
    c_thermal: float = 2.0        # thermal capacitance  [kWh / °C]
    r_thermal: float = 1.5        # thermal resistance    [°C / kW]
    t_comfort_min: float = 22.0   # comfort lower bound   [°C]
    t_comfort_max: float = 26.0   # comfort upper bound   [°C]
    t_init: float = 24.0          # initial indoor temp   [°C]
    q_internal_kw: float = 2.0    # internal heat gains   [kW]


@dataclass
class GeneratorConfig:
    """Dispatchable thermal generator with ramp limits."""
    p_min_kw: float = 0.0         # can be fully off
    p_max_kw: float = 100.0
    ramp_up: float = 30.0         # max increase  [kW / h]
    ramp_down: float = 30.0       # max decrease  [kW / h]
    fuel_cost: float = 0.12       # $/kWh
    emission_factor: float = 0.50 # kg CO₂ / kWh
    p_init_kw: float = 40.0       # output at t = 0


@dataclass
class RenewableConfig:
    """Solar PV array + wind turbine rated nameplate capacities."""
    pv_capacity_kw: float = 150.0
    wind_capacity_kw: float = 80.0


@dataclass
class GridConfig:
    """Point-of-common-coupling limits with the external grid."""
    p_import_max_kw: float = 200.0
    p_export_max_kw: float = 100.0


# ── Master configuration ────────────────────────────────────────────────

@dataclass
class VPPConfig:
    """
    Top-level simulation configuration.

    Attributes
    ----------
    T  : number of time steps (hours in a day-ahead schedule)
    dt : length of each time step [h]
    w_* : multi-objective optimisation weights
    """
    T: int = 24
    dt: float = 1.0

    # Optimisation weights (Eq. from report p. 11)
    w_cost: float = 1.0
    w_peak: float = 0.5
    w_emission: float = 0.3
    w_degradation: float = 0.1
    w_curtailment: float = 0.2

    # Sub-configs
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    ev: EVConfig = field(default_factory=EVConfig)
    hvac: HVACConfig = field(default_factory=HVACConfig)
    generator: GeneratorConfig = field(default_factory=GeneratorConfig)
    renewable: RenewableConfig = field(default_factory=RenewableConfig)
    grid: GridConfig = field(default_factory=GridConfig)

