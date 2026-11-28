# ⚡ Electro-Thermal VPP Flexibility-Gap Prototype

**Energy Management Challenges in Multi-Asset Virtual Power Plants and Their Impact on Grid Performance**

> Minor Project — Department of Mechanical Engineering, BIT Mesra

---

## What This Does

This prototype **quantifies the flexibility gap** between an idealised Virtual Power Plant (VPP) and one that enforces real-world physical and thermodynamic constraints across both **electrical and thermal** subsystems over a 24-hour day-ahead schedule:

| Scenario | Description |
|----------|-------------|
| **A — Uncoordinated** | Each asset follows local rules (no central controller) |
| **B — Ideal VPP** | Central optimisation with identical nameplate ratings, relaxing operational physical limits |
| **C — Constrained VPP** | Central optimisation enforcing all electrical, thermal, and mechanical constraints |

### Assets Modelled

- 🔋 **Battery BESS** — SOC limits, charge/discharge power, round-trip efficiency
- 🔥 **CHP (Combined Heat & Power)** — Coupled electrical + recovered thermal heat ($\alpha_{\text{HTP}} = 1.25$) & ramp-rate limits
- ♨️ **Gas-Fired Boiler** — Auxiliary thermal peak shaving ($\eta = 88\%$)
- 🧊 **Thermal Energy Storage (TES)** — First-law energy balance with `1.5%/h` standby heat loss & SOC limits
- 🚗 **Electric Vehicle** — Plug-in/plug-out availability, departure SOC requirement
- ❄️ **HVAC** — Building envelope RC thermal model, comfort band, & ambient-temperature-dependent COP derating
- ☀️ **Solar PV + 🌬️ Wind** — Ranchi weather-driven availability (Open-Meteo ERA5) with PV cell-temperature derating

### Data Sources
- **Meteorology:** Open-Meteo ERA5 Archive for BIT Mesra, Ranchi (`23.4123° N, 85.4399° E`, `2025-05-15`)
- **Tariff:** JBVNL / CERC-aligned Indian Time-of-Day (ToD) tariff (`₹5.50 / ₹7.00 / ₹8.80 per kWh`)

---

## Quick Start

```bash
# 1. Install dependencies
cd vpp_prototype
pip install -r requirements.txt

# 2. Run the full simulation (generates 7 figures, bottleneck attribution & sensitivity sweeps)
python main.py

# 3. Quick run (skip sensitivity sweep)
python main.py --quick

# 4. Run physics & constraint verification tests
python -m unittest discover -s tests -v

# 5. Launch the interactive dashboard
streamlit run dashboard.py
```

## Project Structure

```
vpp_prototype/
├── config.py                  # Electrical & thermal asset parameters (dataclass-based)
├── profiles.py                # Official Ranchi weather + Indian ToD tariff loader
├── data/official_vpp_data.csv # Cached 24-hour Ranchi weather, load & tariff data
├── optimizer.py               # Coupled electro-thermal CVXPY LP + rule-based baseline
├── analysis.py                # KPIs, flexibility-gap & asset bottleneck attribution
├── visualize.py               # 7 publication-quality Matplotlib figures
├── main.py                    # CLI entry point
├── dashboard.py               # Streamlit + Plotly interactive explorer
├── tests/test_vpp_physics.py  # Automated physics & constraint verification suite
├── requirements.txt           # Python dependencies
└── output/                    # Generated figures
```
