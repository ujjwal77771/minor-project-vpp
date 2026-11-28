#!/usr/bin/env python3
"""
main.py — Electro-Thermal VPP Flexibility-Gap Prototype
========================================================
Runs all three scenarios (Uncoordinated, Ideal VPP, Constrained VPP),
computes KPIs, attributes bottlenecks per physical asset, runs sensitivity
sweeps, and generates publication-quality figures.

Usage
-----
    python main.py              # full run with figures + sensitivity
    python main.py --quick      # skip sensitivity sweep (faster)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from config import VPPConfig
from profiles import generate_profiles, DEFAULT_CSV
from optimizer import run_optimisation, simulate_uncoordinated
from analysis import (
    compute_metrics,
    flexibility_gap,
    attribute_bottlenecks,
    run_sensitivity,
)
from visualize import generate_all_figures


def _header(text: str):
    w = 64
    print("\n" + "═" * w)
    print(f"  {text}")
    print("═" * w)


def _print_metrics_table(metrics_dict: dict):
    keys = list(next(iter(metrics_dict.values())).keys())
    hdr  = f"{'Metric':<24s}  {'A: Uncoord':>12s}  {'B: Ideal':>12s}  {'C: Constr':>12s}"
    print("\n" + hdr)
    print("─" * len(hdr))
    for k in keys:
        vals = [metrics_dict[s][k] for s in ["A", "B", "C"]]
        print(f"  {k:<22s}  {vals[0]:>12}  {vals[1]:>12}  {vals[2]:>12}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Electro-Thermal VPP Flexibility-Gap Prototype")
    parser.add_argument("--quick", action="store_true",
                        help="Skip sensitivity sweep for faster execution")
    parser.add_argument("--source", choices=["official", "synthetic"], default="official",
                        help="Data source: 'official' (Open-Meteo Ranchi + JBVNL ToD) or 'synthetic'")
    args = parser.parse_args()

    cfg = VPPConfig()
    profiles = generate_profiles(cfg, seed=42, source=args.source)
    print(f"\n📡 Data source: {profiles.get('source', args.source)}")

    # ── Scenario A: Uncoordinated ────────────────────────────────────
    _header("Scenario A — Uncoordinated Dispatch")
    t0 = time.perf_counter()
    res_A = simulate_uncoordinated(cfg, profiles)
    print(f"  ✓ completed in {time.perf_counter() - t0:.2f}s  (rule-based)")

    # ── Scenario B: Ideal Coordinated VPP (same nameplate ratings) ───
    _header("Scenario B — Ideal Coordinated VPP")
    t0 = time.perf_counter()
    res_B = run_optimisation(cfg, profiles, mode="ideal")
    print(f"  ✓ completed in {time.perf_counter() - t0:.2f}s  (solver: {res_B['status']})")

    # ── Scenario C: Physically Constrained VPP ───────────────────────
    _header("Scenario C — Physically Constrained VPP")
    t0 = time.perf_counter()
    res_C = run_optimisation(cfg, profiles, mode="constrained")
    print(f"  ✓ completed in {time.perf_counter() - t0:.2f}s  (solver: {res_C['status']})")

    results = {"A": res_A, "B": res_B, "C": res_C}

    # ── Metrics ──────────────────────────────────────────────────────
    _header("Performance Metrics")
    metrics_dict = {s: compute_metrics(results[s], profiles, cfg) for s in ["A", "B", "C"]}
    _print_metrics_table(metrics_dict)

    # ── Flexibility gap ──────────────────────────────────────────────
    _header("Flexibility Gap")
    fg = flexibility_gap(res_B, res_C, cfg, profiles)
    print(f"  Upward gap   :  {fg['gap_up_%']:.1f} %")
    print(f"  Downward gap :  {fg['gap_down_%']:.1f} %")
    print(f"  Total gap    :  {fg['gap_total_%']:.1f} %")

    # ── Asset Bottleneck Attribution (Objective 7) ───────────────────
    _header("Asset Bottleneck Attribution (Objective 7)")
    attribution = attribute_bottlenecks(res_B, res_C, cfg, profiles, run_optimisation)
    for asset, share in attribution.items():
        print(f"  {asset:<22s}:  {share:>5.1f} %")

    # ── Sensitivity (optional) ───────────────────────────────────────
    sweep_results = {}
    if not args.quick:
        _header("Sensitivity Analysis")
        sweeps = {
            "Battery Capacity [kWh]": {
                "values": np.linspace(50, 400, 8),
                "setter": lambda c, v: setattr(c.battery, "capacity_kwh", v),
            },
            "SOC Band Width": {
                "values": np.linspace(0.2, 0.9, 8),
                "setter": lambda c, v: (setattr(c.battery, "soc_min", (1 - v) / 2),
                                         setattr(c.battery, "soc_max", 1 - (1 - v) / 2)),
            },
            "CHP Ramp Rate [kW/h]": {
                "values": np.linspace(5, 80, 8),
                "setter": lambda c, v: (setattr(c.chp, "ramp_up", v),
                                         setattr(c.chp, "ramp_down", v)),
            },
            "Comfort Band [°C]": {
                "values": np.linspace(1, 10, 8),
                "setter": lambda c, v: (setattr(c.hvac, "t_comfort_min", 24 - v / 2),
                                         setattr(c.hvac, "t_comfort_max", 24 + v / 2)),
            },
        }
        for name, s in sweeps.items():
            print(f"  sweeping {name} …", end="", flush=True)
            gaps = run_sensitivity(cfg, profiles, run_optimisation,
                                   name, s["values"], s["setter"])
            sweep_results[name] = {"values": list(s["values"]), "gaps": gaps}
            print(f"  done  (gap range {min(gaps):.1f}–{max(gaps):.1f} %)")
    else:
        print("\n  ⏭  sensitivity sweep skipped (--quick mode)")

    # ── Figures ──────────────────────────────────────────────────────
    out_dir = Path(__file__).parent / "output"
    generate_all_figures(results, metrics_dict, fg, profiles, cfg,
                         sweep_results, out_dir, attribution=attribution,
                         csv_path=DEFAULT_CSV)

    _header("Done")
    print(f"  Results and figures → {out_dir.resolve()}")
    print("  Run the interactive dashboard:\n")
    print("    streamlit run dashboard.py\n")


if __name__ == "__main__":
    main()
