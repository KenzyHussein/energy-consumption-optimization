
"""
Member 6: Visualization Module
Energy Consumption Optimization Project

Generates:
1. Historical hourly consumption
2. Electricity price profile
3. Original convex objective
4. Non-convex square-root objective
5. Restored convex objective (chord approximation)
6. Actual vs optimized consumption
7. Electricity cost comparison

All figures are saved in results/figures/.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"

HOURLY_FILE = PROCESSED_DIR / "hourly_consumption_with_tariff.csv"
DAILY_FILE = PROCESSED_DIR / "daily_consumption_cost_complete.csv"

ORIGINAL_FILE = RESULTS_DIR / "original_convex_results.csv"
RESTORED_FILE = RESULTS_DIR / "restored_convex_results.csv"


# Create output folders automatically

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
TABLES_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. LOAD PROJECT DATA
# ============================================================

def load_visualization_data():

    hourly_df = pd.read_csv(HOURLY_FILE)
    daily_df = pd.read_csv(DAILY_FILE)

    original_df = pd.read_csv(ORIGINAL_FILE)
    restored_df = pd.read_csv(RESTORED_FILE)

    # Select the same day used by the optimization models

    selected_day = daily_df.iloc[0]
    selected_date = str(selected_day["date"])

    # Filter actual hourly consumption for that date

    hourly_df["date"] = (
        pd.to_datetime(hourly_df["datetime"]).dt.strftime("%Y-%m-%d")
    )

    selected_hourly = (
        hourly_df[hourly_df["date"] == selected_date]
        .sort_values("hour")
        .copy()
    )

    # Sort optimization results by hour

    original_df = original_df.sort_values("hour").reset_index(drop=True)

    restored_df = restored_df.sort_values("hour").reset_index(drop=True)

    # Basic validation

    if len(selected_hourly) != 24:
        raise ValueError(
            f"Expected 24 historical hourly readings for {selected_date}, "
            f"but found {len(selected_hourly)}."
        )

    if len(original_df) != 24 or len(restored_df) != 24:
        raise ValueError(
            "Original and restored optimization files must each "
            "contain 24 hourly observations."
        )

    return {
        "hourly": selected_hourly,
        "daily": selected_day,
        "original": original_df,
        "restored": restored_df,
        "date": selected_date
    }


# ============================================================
# 3. FIGURE 1: HISTORICAL HOURLY CONSUMPTION
# ============================================================

def plot_hourly_consumption(data):

    hourly = data["hourly"]

    plt.figure(figsize=(11, 6))

    plt.plot(
        hourly["hour"],
        hourly["hourly_energy_kwh"],
        marker="o",
        linewidth=2,
        label="Actual hourly consumption"
    )

    plt.axhline(
        hourly["hourly_energy_kwh"].mean(),
        linestyle="--",
        linewidth=1.5,
        label="Average consumption"
    )

    plt.title(
        f"Historical Hourly Electricity Consumption ({data['date']})",
        fontsize=14
    )

    plt.xlabel("Hour of the Day")
    plt.ylabel("Energy Consumption (kWh)")

    plt.xticks(range(24))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "01_hourly_consumption.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 4. FIGURE 2: ELECTRICITY PRICE PROFILE
# ============================================================

def plot_electricity_prices(data):

    hourly = data["hourly"]

    plt.figure(figsize=(11, 6))

    plt.step(
        hourly["hour"],
        hourly["price_eur_per_kwh"],
        where="mid",
        linewidth=2,
        label="Electricity price"
    )

    plt.title(
        "Hourly Electricity Tariff Profile",
        fontsize=14
    )

    plt.xlabel("Hour of the Day")
    plt.ylabel("Electricity Price (EUR/kWh)")

    plt.xticks(range(24))
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "02_electricity_prices.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 5. FIGURE 3: ORIGINAL CONVEX OBJECTIVE
# ============================================================

def plot_original_objective(data):

    prices = data["hourly"]["price_eur_per_kwh"].to_numpy()

    x_max = float(data["daily"]["maximum_hourly_energy_kwh"])

    energy = np.linspace(0, x_max, 200)

    peak_price = prices.max()
    off_peak_price = prices.min()

    plt.figure(figsize=(10, 6))

    plt.plot(
        energy,
        peak_price * energy,
        linewidth=2.5,
        label=f"Peak price = {peak_price:.4f} EUR/kWh"
    )

    plt.plot(
        energy,
        off_peak_price * energy,
        linewidth=2.5,
        label=f"Off-peak price = {off_peak_price:.4f} EUR/kWh"
    )

    plt.title(
        "Original Convex Objective Function: Cost vs Consumption",
        fontsize=14
    )

    plt.xlabel("Hourly Energy Consumption (kWh)")
    plt.ylabel("Hourly Electricity Cost (EUR)")

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "03_original_convex_objective.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 6. FIGURE 4: NON-CONVEX OBJECTIVE
# ============================================================

def plot_nonconvex_objective(data):

    prices = data["hourly"]["price_eur_per_kwh"].to_numpy()

    x_max = float(data["daily"]["maximum_hourly_energy_kwh"])

    energy = np.linspace(0, x_max, 200)

    peak_price = prices.max()
    off_peak_price = prices.min()

    plt.figure(figsize=(10, 6))

    plt.plot(
        energy,
        peak_price * np.sqrt(energy),
        linewidth=2.5,
        label="Peak-price square-root objective"
    )

    plt.plot(
        energy,
        off_peak_price * np.sqrt(energy),
        linewidth=2.5,
        label="Off-peak square-root objective"
    )

    plt.title(
        "Non-Convex Objective Function: Square Root Modification",
        fontsize=14
    )

    plt.xlabel("Hourly Energy Consumption (kWh)")
    plt.ylabel("Modified Objective Value")

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "04_nonconvex_objective.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 7. FIGURE 5: RESTORED CONVEX OBJECTIVE
# ============================================================

def plot_restored_objective(data):

    prices = data["hourly"]["price_eur_per_kwh"].to_numpy()

    x_max = float(data["daily"]["maximum_hourly_energy_kwh"])

    energy = np.linspace(0, x_max, 200)

    peak_price = prices.max()
    off_peak_price = prices.min()

    # Original concave square-root function

    peak_sqrt = peak_price * np.sqrt(energy)

    # Linear chord approximation

    peak_chord = (
        peak_price * energy / np.sqrt(x_max)
    )

    offpeak_sqrt = off_peak_price * np.sqrt(energy)

    offpeak_chord = (
        off_peak_price * energy / np.sqrt(x_max)
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        energy,
        peak_sqrt,
        linewidth=2.5,
        label="Peak-price square-root function"
    )

    plt.plot(
        energy,
        peak_chord,
        linestyle="--",
        linewidth=2.5,
        label="Peak-price linear chord"
    )

    plt.plot(
        energy,
        offpeak_sqrt,
        linewidth=2,
        label="Off-peak square-root function"
    )

    plt.plot(
        energy,
        offpeak_chord,
        linestyle="--",
        linewidth=2,
        label="Off-peak linear chord"
    )

    plt.title(
        "Restoring Convexity Using a Linear Chord Approximation",
        fontsize=14
    )

    plt.xlabel("Hourly Energy Consumption (kWh)")
    plt.ylabel("Objective Value")

    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "05_restored_convex_objective.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 8. FIGURE 6: ACTUAL VS OPTIMIZED CONSUMPTION
# ============================================================

def plot_consumption_comparison(data):

    hourly = data["hourly"]
    original = data["original"]
    restored = data["restored"]

    hours = np.arange(24)

    plt.figure(figsize=(12, 6))

    plt.plot(
        hours,
        hourly["hourly_energy_kwh"],
        marker="o",
        linewidth=2,
        label="Actual consumption"
    )

    plt.plot(
        hours,
        original["optimal_consumption_kwh"],
        marker="s",
        linestyle="--",
        linewidth=2,
        label="Original optimized consumption"
    )

    plt.plot(
        hours,
        restored["optimal_consumption_kwh"],
        marker="^",
        linestyle=":",
        linewidth=2,
        label="Restored optimized consumption"
    )

    plt.title(
        "Actual vs Original and Restored Optimal Consumption",
        fontsize=14
    )

    plt.xlabel("Hour of the Day")
    plt.ylabel("Energy Consumption (kWh)")

    plt.xticks(hours)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "06_consumption_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 9. FIGURE 7: COST COMPARISON
# ============================================================

def plot_cost_comparison(data):

    daily = data["daily"]
    original = data["original"]
    restored = data["restored"]

    actual_cost = float(daily["daily_cost_eur"])

    original_cost = float(original["hourly_cost_eur"].sum())

    restored_cost = float(restored["hourly_cost_eur"].sum())

    labels = [
        "Actual recorded cost",
        "Original optimized cost",
        "Restored optimized cost"
    ]

    values = [
        actual_cost,
        original_cost,
        restored_cost
    ]

    plt.figure(figsize=(10, 6))

    bars = plt.bar(
        labels,
        values,
        width=0.55
    )

    plt.title(
        "Comparison of Actual and Optimized Electricity Costs",
        fontsize=14
    )

    plt.ylabel("Total Daily Electricity Cost (EUR)")

    plt.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=10)

    # Display values above bars

    for bar, value in zip(bars, values):

        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"€{value:.2f}",
            ha="center",
            va="bottom"
        )

    plt.tight_layout()

    plt.savefig(
        FIGURES_DIR / "07_cost_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()


# ============================================================
# 10. RUN ALL VISUALIZATIONS
# ============================================================

def generate_all_visualizations():

    print("\n" + "=" * 60)
    print("MEMBER 6: VISUALIZATION AND RESULTS ANALYSIS")
    print("=" * 60)

    data = load_visualization_data()

    print("\nSelected date:", data["date"])

    print("\nGenerating figures...\n")

    plot_hourly_consumption(data)
    print("Figure 1 completed: Hourly consumption")

    plot_electricity_prices(data)
    print("Figure 2 completed: Electricity prices")

    plot_original_objective(data)
    print("Figure 3 completed: Original convex objective")

    plot_nonconvex_objective(data)
    print("Figure 4 completed: Non-convex objective")

    plot_restored_objective(data)
    print("Figure 5 completed: Restored convex objective")

    plot_consumption_comparison(data)
    print("Figure 6 completed: Consumption comparison")

    plot_cost_comparison(data)
    print("Figure 7 completed: Cost comparison")

    print("\nAll seven figures generated successfully!")

    print("\nOutput directory:")
    print(FIGURES_DIR)


if __name__ == "__main__":

    generate_all_visualizations()
