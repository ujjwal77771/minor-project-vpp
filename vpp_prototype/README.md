# ⚡ VPP Flexibility-Gap Prototype

**Energy Management Challenges in Multi-Asset Virtual Power Plants and Their Impact on Grid Performance**

> Minor Project — Department of Mechanical Engineering, BIT Mesra

---

## What This Does

This prototype **quantifies the flexibility gap** between an idealised Virtual Power Plant (VPP) and one that respects real-world physical constraints. It runs three scenarios over a 24-hour day-ahead schedule:

| Scenario | Description |
|----------|-------------|
| **A — Uncoordinated** | Each asset follows local rules (no central controller) |
| **B — Ideal VPP** | Central optimisation with relaxed constraints (full SOC range, no ramp limits, etc.) |
| **C — Constrained VPP** | Central optimisation with all physical constraints enforced |

### Assets Modelled

- 🔋 **Battery BESS** — SOC limits, charge/discharge power, round-trip efficiency
- 🚗 **Electric Vehicle** — plug-in/plug-out availability, departure SOC requirement
- ❄️ **HVAC** — lumped thermal model, comfort band constraints
- 🏭 **Thermal Generator** — ramp-rate limits, capacity bounds
- ☀️ **Solar PV + 🌬️ Wind** — weather-dependent availability, curtailment

### Key Output: The Flexibility Gap

$$\text{FG} = \frac{F_{\text{ideal}} - F_{\text{constrained}}}{F_{\text{ideal}}} \times 100\%$$

---

## Quick Start

```bash
# 1. Install dependencies
cd vpp_prototype
pip install -r requirements.txt

# 2. Run the full simulation (generates figures + sensitivity analysis)
python main.py

# 3. Quick run (skip sensitivity sweep)
python main.py --quick

# 4. Launch the interactive dashboard
streamlit run dashboard.py
```

## Project Structure

```
vpp_prototype/
├── config.py          # All asset parameters (dataclass-based)
├── profiles.py        # Synthetic 24-hour demand/solar/wind/price profiles
├── optimizer.py       # CVXPY linear programme + rule-based simulation
├── analysis.py        # Metrics computation & flexibility-gap calculation
├── visualize.py       # Publication-quality matplotlib figures
├── main.py            # CLI entry point — runs everything
├── dashboard.py       # Streamlit interactive dashboard
├── requirements.txt   # Python dependencies
└── output/            # Generated figures (created on first run)
```

## Generated Figures

| # | Figure | Description |
|---|--------|-------------|
| 1 | `01_dispatch_comparison.png` | Stacked power dispatch for all 3 scenarios |
| 2 | `02_soc_trajectories.png` | Battery & EV state-of-charge over 24 h |
| 3 | `03_temperature.png` | Indoor temperature vs. comfort band |
| 4 | `04_flexibility_gap.png` | Flexibility envelopes + aggregate gap bar chart |
| 5 | `05_radar_comparison.png` | Normalised radar chart of all KPIs |
| 6 | `06_sensitivity_analysis.png` | Gap vs. battery capacity, ramp rate, comfort band, SOC width |

## Technical Details

- **Optimiser:** CVXPY with CLARABEL solver (LP formulation)
- **Time resolution:** 1 hour × 24 steps
- **Objective:** Multi-objective weighted sum (cost + peak + emissions + degradation + curtailment)
- **Thermal model:** Single-zone lumped capacitance (Wang et al. [7])
- **EV model:** Time-window availability + departure SOC (Thie et al. [8])

## References

See the full reference list in the project report (MIDSEM_REPORT.pdf).

