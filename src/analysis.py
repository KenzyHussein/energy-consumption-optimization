
"""
Member 6: Results Analysis Module

Analyzes and compares:
- Historical household consumption
- Original convex optimization
- Restored convex optimization

Exports a comparison table and prints key findings.
"""

from pathlib import Path

import pandas as pd
import numpy as np


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
TABLES_DIR = RESULTS_DIR / "tables"

HOURLY_FILE = PROCESSED_DIR / "hourly_consumption_with_tariff.csv"
DAILY_FILE = PROCESSED_DIR / "daily_consumption_cost_complete.csv"

ORIGINAL_FILE = RESULTS_DIR / "original_convex_results.csv"
RESTORED_FILE = RESULTS_DIR / "restored_convex_results.csv"


# ============================================================
# 2. LOAD DATA
# ============================================================

def load_analysis_data():

    hourly = pd.read_csv(HOURLY_FILE)
    daily = pd.read_csv(DAILY_FILE)

    original = pd.read_csv(ORIGINAL_FILE)
    restored = pd.read_csv(RESTORED_FILE)

    selected_day = daily.iloc[0]

    selected_date = str(selected_day["date"])

    hourly["date"] = (
        pd.to_datetime(hourly["datetime"]).dt.strftime("%Y-%m-%d")
    )

    selected_hourly = hourly[
        hourly["date"] == selected_date
    ].copy()

    return {
        "hourly": selected_hourly,
        "daily": selected_day,
        "original": original,
        "restored": restored,
        "date": selected_date
    }


# ============================================================
# 3. CALCULATE PERFORMANCE METRICS
# ============================================================

def calculate_metrics(data):

    hourly = data["hourly"]

    daily = data["daily"]

    original = data["original"]

    restored = data["restored"]

    # Historical consumption

    actual_energy = float(
        hourly["hourly_energy_kwh"].sum()
    )

    actual_cost = float(
        daily["daily_cost_eur"]
    )

    actual_peak = float(
        hourly["hourly_energy_kwh"].max()
    )

    # Original convex model

    original_energy = float(
        original["optimal_consumption_kwh"].sum()
    )

    original_cost = float(
        original["hourly_cost_eur"].sum()
    )

    original_peak = float(
        original["optimal_consumption_kwh"].max()
    )

    # Restored convex model

    restored_energy = float(
        restored["optimal_consumption_kwh"].sum()
    )

    restored_cost = float(
        restored["hourly_cost_eur"].sum()
    )

    restored_peak = float(
        restored["optimal_consumption_kwh"].max()
    )

    # Cost savings

    savings = actual_cost - original_cost

    savings_percentage = (
        savings / actual_cost * 100
        if actual_cost != 0 else 0
    )

    # Differences between original and restored models

    cost_difference = abs(original_cost - restored_cost)

    energy_difference = abs(
        original_energy - restored_energy
    )

    peak_difference = abs(
        original_peak - restored_peak
    )

    metrics = {

        "Actual recorded cost (EUR)": actual_cost,

        "Original optimized cost (EUR)": original_cost,

        "Restored optimized cost (EUR)": restored_cost,

        "Cost savings (EUR)": savings,

        "Cost savings (%)": savings_percentage,

        "Actual energy (kWh)": actual_energy,

        "Original optimized energy (kWh)": original_energy,

        "Restored optimized energy (kWh)": restored_energy,

        "Actual peak load (kWh)": actual_peak,

        "Original optimized peak load (kWh)": original_peak,

        "Restored optimized peak load (kWh)": restored_peak,

        "Original vs restored cost difference (EUR)": cost_difference,

        "Original vs restored energy difference (kWh)": energy_difference,

        "Original vs restored peak difference (kWh)": peak_difference
    }

    return metrics


# ============================================================
# 4. CREATE COMPARISON TABLE
# ============================================================

def create_comparison_table(data, metrics):

    daily = data["daily"]

    rows = [

        {
            "Metric": "Daily electricity cost (EUR)",
            "Actual": metrics["Actual recorded cost (EUR)"],
            "Original convex": metrics["Original optimized cost (EUR)"],
            "Restored convex": metrics["Restored optimized cost (EUR)"]
        },

        {
            "Metric": "Total energy (kWh)",
            "Actual": metrics["Actual energy (kWh)"],
            "Original convex": metrics["Original optimized energy (kWh)"],
            "Restored convex": metrics["Restored optimized energy (kWh)"]
        },

        {
            "Metric": "Maximum hourly load (kWh)",
            "Actual": metrics["Actual peak load (kWh)"],
            "Original convex": metrics["Original optimized peak load (kWh)"],
            "Restored convex": metrics["Restored optimized peak load (kWh)"]
        },

        {
            "Metric": "Average hourly consumption (kWh)",
            "Actual": metrics["Actual energy (kWh)"] / 24,
            "Original convex": metrics["Original optimized energy (kWh)"] / 24,
            "Restored convex": metrics["Restored optimized energy (kWh)"] / 24
        },

        {
            "Metric": "Cost savings (%)",
            "Actual": 0,
            "Original convex": metrics["Cost savings (%)"],
            "Restored convex": (
                (metrics["Actual recorded cost (EUR)"]
                 - metrics["Restored optimized cost (EUR)"])
                / metrics["Actual recorded cost (EUR)"] * 100
            )
        }
    ]

    comparison_df = pd.DataFrame(rows)

    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    output_file = TABLES_DIR / "member6_results_comparison.csv"

    comparison_df.to_csv(output_file, index=False)

    return comparison_df


# ============================================================
# 5. PRINT RESULTS AND INTERPRETATION
# ============================================================

def analyze_results():

    data = load_analysis_data()

    metrics = calculate_metrics(data)

    comparison_df = create_comparison_table(data, metrics)

    print("\n" + "=" * 65)

    print("MEMBER 6: ENERGY OPTIMIZATION RESULTS ANALYSIS")

    print("=" * 65)

    print("\nSelected date:", data["date"])

    print("\nCOMPARISON TABLE")

    print(comparison_df.to_string(index=False))

    print("\n" + "-" * 65)

    print("KEY FINDINGS")

    print("-" * 65)

    print(
        f"\nActual recorded electricity cost: "
        f"EUR {metrics['Actual recorded cost (EUR)']:.4f}"
    )

    print(
        f"Original optimized electricity cost: "
        f"EUR {metrics['Original optimized cost (EUR)']:.4f}"
    )

    print(
        f"Restored optimized electricity cost: "
        f"EUR {metrics['Restored optimized cost (EUR)']:.4f}"
    )

    print(
        f"\nCost savings: "
        f"{metrics['Cost savings (%)']:.2f}%"
    )

    print(
        f"\nOriginal optimized energy: "
        f"{metrics['Original optimized energy (kWh)']:.4f} kWh"
    )

    print(
        f"Restored optimized energy: "
        f"{metrics['Restored optimized energy (kWh)']:.4f} kWh"
    )

    print(
        f"\nOriginal peak load: "
        f"{metrics['Original optimized peak load (kWh)']:.4f} kWh"
    )

    print(
        f"Restored peak load: "
        f"{metrics['Restored optimized peak load (kWh)']:.4f} kWh"
    )

    print("\nORIGINAL VS RESTORED MODEL")

    print(
        "Cost difference:",
        f"{metrics['Original vs restored cost difference (EUR)']:.10f} EUR"
    )

    print(
        "Energy difference:",
        f"{metrics['Original vs restored energy difference (kWh)']:.10f} kWh"
    )

    print(
        "Peak-load difference:",
        f"{metrics['Original vs restored peak difference (kWh)']:.10f} kWh"
    )

    print("\nINTERPRETATION")

    print(
        "1. The original convex model shifts consumption toward "
        "cheaper electricity hours."
    )

    print(
        "2. The square-root modification creates a concave objective "
        "that cannot be minimized using standard CVXPY DCP rules."
    )

    print(
        "3. The restored chord approximation creates an affine "
        "objective and restores convexity."
    )

    print(
        "4. The original and restored models have the same optimal "
        "consumption schedule because their objectives differ "
        "only by a positive constant factor."
    )

    print(
        "5. The restored model preserves the electricity cost "
        "comparison, even though its modified mathematical "
        "objective value is different."
    )

    print("\nComparison table saved to:")

    print(TABLES_DIR / "member6_results_comparison.csv")

    print("\n" + "=" * 65)

    return metrics, comparison_df


if __name__ == "__main__":

    analyze_results()
